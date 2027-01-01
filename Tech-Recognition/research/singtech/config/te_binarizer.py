import random, os
import subprocess
from copy import deepcopy
import logging
import json
from functools import partial
from pathlib import Path
import glob
import numpy as np
from tqdm import tqdm
import pyworld as pw
import torch
from utils.audio import librosa_wav2spec

from data_gen.tts.base_binarizer import BaseBinarizer, BinarizationError
from utils.commons.hparams import hparams
from utils.commons.indexed_datasets import IndexedDatasetBuilder
from utils.commons.multiprocess_utils import multiprocess_run_tqdm, multiprocess_run_cuda, chunked_multiprocess_run
from utils.audio.align import mel2token_to_dur
from utils.text.text_encoder import build_token_encoder
from utils.audio.pitch_utils import f0_to_coarse, resample_align_curve, hz_to_midi
from utils.audio import get_energy_librosa, get_breathiness_pyworld, get_zcr_librosa
from utils.commons.dataset_utils import pad_or_cut_xd
from modules.pe.rmvpe import RMVPE
import modules.pe.rmvpe.extractor as f0_extractor

# rmvpe = None
f0_dict = None

class TechExtractionBinarizer(BaseBinarizer):
    def __init__(self, processed_data_dir=None):
        super(TechExtractionBinarizer, self).__init__(processed_data_dir)
        # self.spk_map = json.load(open(os.path.join(hparams["processed_data_dir"], "spk_map.json")))
        self.spk_map = set()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def split_train_test_set(self, item_names):
        def parse_selectors(prefixes):
            if not isinstance(prefixes, (list, tuple)):
                raise ValueError("Split selectors must be a list")
            selectors = []
            for prefix in prefixes:
                if not isinstance(prefix, str) or not prefix.rstrip('#').strip():
                    raise ValueError(f"Invalid split selector: {prefix!r}")
                fields = prefix.rstrip('#').split('#')
                if not all(fields):
                    raise ValueError(f"Invalid split selector: {prefix!r}")
                selectors.append(fields)
            return selectors

        def matches(item_name, selectors):
            fields = item_name.split('#')
            return any(fields[:len(selector)] == selector for selector in selectors)

        test_selectors = parse_selectors(hparams['test_prefixes'])
        valid_selectors = parse_selectors(hparams.get('valid_prefixes', []))
        groups = {}
        for item_name in item_names:
            group = tuple(item_name.split('#')[:4])
            groups.setdefault(group, []).append(item_name)
        test_groups = {group for group, members in groups.items()
                       if any(matches(x, test_selectors) for x in members)}
        if valid_selectors:
            valid_groups = {group for group, members in groups.items()
                            if any(matches(x, valid_selectors) for x in members)}
        else:
            group_names = sorted(set(groups) - test_groups)
            random.Random(hparams.get('seed', 42)).shuffle(group_names)
            start, end = self.binarization_args['valid_range']
            target = len(item_names) - start if end == -1 else end - start
            valid_groups = set()
            valid_count = 0
            if target > 0 and len(group_names) < 2:
                raise ValueError("Provide separate validation selectors or at least two non-test groups")
            for group in group_names[:-1]:
                if valid_count >= target:
                    break
                valid_groups.add(group)
                valid_count += len(groups[group])
        if test_groups & valid_groups:
            raise ValueError("Validation and test selectors overlap")
        test_set = {x for group in test_groups for x in groups[group]}
        valid_set = {x for group in valid_groups for x in groups[group]}
        test_item_names = [x for x in item_names if x in test_set]
        valid_item_names = [x for x in item_names if x in valid_set]
        held_out = test_set | valid_set
        train_item_names = [x for x in item_names if x not in held_out]
        logging.info("train {}".format(len(train_item_names)))
        logging.info("valid {}".format(len(valid_item_names)))
        logging.info("test {}".format(len(test_item_names)))
        return train_item_names, test_item_names, valid_item_names

    def load_meta_data(self):
        root_metadata = os.path.join(self.processed_data_dir, 'metadata.json')
        metafile_paths = [root_metadata] if os.path.isfile(root_metadata) else sorted(glob.glob(f"{self.processed_data_dir}/*/metadata.json"))
        if not metafile_paths:
            raise FileNotFoundError(f"No metadata.json found in {self.processed_data_dir}")
        ds_names = "your_dataset_name"
        #metafile_path = hparams.get('metafile_path', f"{self.processed_data_dir}/metadata.json")
        #if ',' in metafile_path:
        #    metafile_paths = metafile_path.split(',')
        #    ds_names = hparams.get('ds_names', ','.join([str(i) for i in range(len(metafile_paths))])).split(',')
        #else:
        #    metafile_paths = [metafile_path]
        #    ds_names = [hparams.get('ds_names', '0')]
        for idx, metafile_path in enumerate(metafile_paths):
            items_list = json.load(open(metafile_path))
            for r in tqdm(items_list, desc=f'| Loading meta data for dataset {ds_names} {idx}.'):
                # print(r)
                item_name = r['item_name']
                if item_name in self.items:
                    raise ValueError(f'Duplicate item name: {item_name}')
                self.items[item_name] = r
                self.item_names.append(item_name)
                self.items[item_name]['ds_name'] = ds_names
                self.items[item_name]['wav_fn'] = os.path.join(f"{self.processed_data_dir}", self.items[item_name]['wav_fn'])
                self.spk_map.add(r['singer'])
        if self.binarization_args['shuffle']:
            random.seed(hparams.get('seed', 42))
            random.shuffle(self.item_names)
        self._train_item_names, self._test_item_names, self._valid_item_names = self.split_train_test_set(self.item_names)
        if not self.item_names:
            raise ValueError("Metadata is empty")
        if not self._train_item_names or not self._valid_item_names or (hparams['test_prefixes'] and not self._test_item_names):
            raise ValueError("Configured train, validation, or test split is empty")

    @property
    def train_item_names(self):
        return self._train_item_names

    @property
    def valid_item_names(self):
        return self._valid_item_names

    @property
    def test_item_names(self):
        return self._test_item_names

    def process(self):
        self.load_meta_data()
        os.makedirs(hparams['binary_data_dir'], exist_ok=True)

        self.spk_map.add('_others')
        self.spk_map = sorted(list(self.spk_map))
        self.spk_map = {self.spk_map[idx]: idx for idx in range(len(self.spk_map))}
        json.dump(self.spk_map, open(f"{hparams['binary_data_dir']}/spk_map.json", 'w'), indent=2)

        self.process_data('valid')
        self.process_data('test')
        self.process_data('train')
    @classmethod
    def process_audio(cls, wav_fn, res, binarization_args):
        wav2spec_dict = librosa_wav2spec(
            wav_fn,
            fft_size=hparams['fft_size'],
            hop_size=hparams['hop_size'],
            win_length=hparams['win_size'],
            num_mels=hparams['audio_num_mel_bins'],
            fmin=hparams['fmin'],
            fmax=hparams['fmax'],
            sample_rate=hparams['audio_sample_rate'],
            loud_norm=hparams['loud_norm'])
        mel = wav2spec_dict['mel']
        wav = wav2spec_dict['wav'].astype(np.float16)
        wav_orig = wav2spec_dict['wav_orig'].astype(np.float16)
        # wav = wav2spec_dict['wav']
        if binarization_args['with_linear']:
            res['linear'] = wav2spec_dict['linear']
        res.update({'mel': mel, 'wav': wav, 'sec': len(wav) / hparams['audio_sample_rate'], 'len': mel.shape[0]})
        return (wav, wav_orig), mel
    @torch.no_grad()
    def process_data(self, prefix):
        data_dir = hparams['binary_data_dir']
        args = []
        builder = IndexedDatasetBuilder(f'{data_dir}/{prefix}')
        process_item = partial(self.process_item, binarization_args=self.binarization_args)
        lengths = []
        total_sec = 0
        meta_data = list(self.meta_data(prefix))
        args = [item for item in meta_data]

        # extract f0
        if args and not hparams.get('f0_filepath', '') and hparams.get('pe', 'pw') == 'rmvpe':
            wav_fns = [item['wav_fn'] for item in args]
            f0s = f0_extractor.extract(wav_fns, ckpt=hparams.get('pe_ckpt', None), sr=hparams['audio_sample_rate'],
                                       hop_size=hparams['hop_size'], fmax=hparams['f0_max'], fmin=hparams['f0_min'],
                                       device=str(self.device))
            args = [{**item, **{'f0': f0s[idx]}} for idx, item in enumerate(args)]

        processed = chunked_multiprocess_run(process_item, args) if args else []
        for item in tqdm(processed, desc='| Processing data', total=len(args)):
            if item is None:
                continue
            if not self.binarization_args['with_wav'] and 'wav' in item:
                del item['wav']
            if not self.binarization_args['with_mel'] and 'mel' in item:
                del item['mel']

            builder.add_item(item)
            lengths.append(item['len'])
            total_sec += item['sec']
        builder.finalize()
        if args and not lengths:
            raise ValueError(f'No items successfully processed for {prefix}')
        np.save(f'{data_dir}/{prefix}_lengths.npy', lengths)
        print(f"| {prefix} total duration: {total_sec:.3f}s")

    @torch.no_grad()
    def process_item(self, item, binarization_args):
        item_name = item['item_name']
        wav_fn = item['wav_fn']
        (wav, wav_orig), mel = self.process_audio(wav_fn, item, binarization_args)
        item['wav'] = wav = wav_orig    # need to be wav_orig, since we make mel again
        length = mel.shape[0]
        try:
            item["spk_id"] = self.spk_map[item["singer"]]

            if hparams.get('f0_filepath', '') == '':
                f0 = None
                pe = hparams.get('pe', 'pw')
                if pe == 'rmvpe':
                    pass
                elif pe == 'pw':
                    f0, _ = pw.harvest(wav.astype(np.double), hparams['audio_sample_rate'],
                                       frame_period=hparams['hop_size'] * 1000 / hparams['audio_sample_rate'])
                    delta_l = length - len(f0)
                    if delta_l < 0:
                        f0 = f0[:length]
                    elif delta_l > 0:
                        f0 = np.concatenate((f0, np.full(delta_l, fill_value=f0[-1])), axis=0)
            else:
                global f0_dict
                # NOTE: f0 的 sr 和 hopsize，必须和本 config 所设定的一致！
                if f0_dict is None:
                    f0_filepaths = hparams.get('f0_filepath', '')
                    if ',' in f0_filepaths:
                        f0_filepaths = f0_filepaths.split(',')
                        f0_dict = {}
                        for f0_filepath in f0_filepaths:
                            _f0_dict = np.load(f0_filepath, allow_pickle=True).item()
                            f0_dict = {**f0_dict, **_f0_dict}
                    else:
                        f0_dict = np.load(f0_filepaths, allow_pickle=True).item()
                f0 = f0_dict[item_name]
                if abs(f0.shape[0] - length) < 5:
                    f0 = pad_or_cut_xd(torch.from_numpy(f0), length).numpy()
                assert len(f0) == length

            if f0 is not None:
                item['f0'] = f0

            mel2ph, mel2word, dur_word = self.process_align(item["ph_durs"], mel, item.get('ph2words', None))
            item['mel2ph']= mel2ph
            if mel2word is not None:
                item['mel2word'], item['dur_word'] = mel2word, dur_word

            if binarization_args.get('with_breathiness', False):
                breathiness = get_breathiness_pyworld(wav, item['f0'], length, hparams)
                item['breathiness'] = breathiness

            if binarization_args.get('with_energy', False):
                energy = get_energy_librosa(wav, length, hparams)
                item['energy'] = energy

            if binarization_args.get('with_zcr', False):
                zcr = get_zcr_librosa(wav, length, hparams)
                item['zcr'] = zcr

        except BinarizationError as e:
            print(f"| Skip item ({e}). item_name: {item_name}, wav_fn: {wav_fn}")
            return None
        return item

    @staticmethod
    def process_align(ph_durs, mel, ph2words= None, hop_size=hparams['hop_size'], audio_sample_rate=hparams['audio_sample_rate']):
        mel2ph = np.zeros([mel.shape[0]], int)
        startTime = 0

        for i_ph in range(len(ph_durs)):
            start_frame = int(startTime * audio_sample_rate / hop_size + 0.5)
            end_frame = int((startTime + ph_durs[i_ph]) * audio_sample_rate / hop_size + 0.5)
            mel2ph[start_frame:end_frame] = i_ph + 1
            startTime = startTime + ph_durs[i_ph]

        mel2word, dur_word = None, None
        if ph2words is not None and len(ph2words):
            word_indices = np.asarray(ph2words, dtype=int)
            if len(word_indices) and word_indices.min() == 0:
                word_indices = word_indices + 1
            mel2word = [int(word_indices[p - 1]) if p > 0 else 0 for p in mel2ph]
            dur_word = np.bincount(mel2word, minlength=int(word_indices.max()) + 1)[1:].tolist()
        return mel2ph, mel2word, dur_word

class OutDomainTechExtractionBinarizer(TechExtractionBinarizer):
    def load_meta_data(self):
        metafile_paths = glob.glob(f"{self.processed_data_dir}/meta.json")
        ds_names = "your_dataset_name"
        #metafile_path = hparams.get('metafile_path', f"{self.processed_data_dir}/metadata.json")
        #if ',' in metafile_path:
        #    metafile_paths = metafile_path.split(',')
        #    ds_names = hparams.get('ds_names', ','.join([str(i) for i in range(len(metafile_paths))])).split(',')
        #else:
        #    metafile_paths = [metafile_path]
        #    ds_names = [hparams.get('ds_names', '0')]
        for idx, metafile_path in enumerate(metafile_paths):
            items_list = json.load(open(metafile_path))
            for r in tqdm(items_list, desc=f'| Loading meta data for dataset {ds_names} {idx}.'):
                item_name = r['item_name']
                if item_name in self.items:
                    raise ValueError(f'Duplicate item name: {item_name}')
                self.items[item_name] = r
                self.item_names.append(item_name)
                self.items[item_name]['ds_name'] = ds_names
                self.items[item_name]['wav_fn'] = os.path.join(f"{self.processed_data_dir}", self.items[item_name]['wav_fn'])
                self.spk_map.add(r['singer'])
        if self.binarization_args['shuffle']:
            random.seed(hparams.get('seed', 42))
            random.shuffle(self.item_names)
        self._train_item_names, self._test_item_names, self._valid_item_names = self.split_train_test_set(self.item_names)

    def split_train_test_set(self, item_names):
        return [], deepcopy(item_names), []

    def process(self):
        self.load_meta_data()
        os.makedirs(hparams['binary_data_dir'], exist_ok=True)

        self.spk_map.add('_others')
        self.spk_map = sorted(list(self.spk_map))
        self.spk_map = {self.spk_map[idx]: idx for idx in range(len(self.spk_map))}
        json.dump(self.spk_map, open(f"{hparams['binary_data_dir']}/spk_map.json", 'w'), indent=2)

        self.process_data('test')
