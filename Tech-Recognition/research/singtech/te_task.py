import os
import sys
import traceback
import warnings
import types

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torchmetrics.functional.classification import binary_auroc, binary_recall, binary_f1_score, binary_precision, binary_accuracy
import matplotlib.pyplot as plt
from tqdm import tqdm
import mir_eval
import pretty_midi
import glob
import filecmp
import pandas as pd

import utils
from utils import seed_everything
from utils.commons.hparams import hparams
from tasks.tts.tts_utils import parse_dataset_configs
from utils.audio.io import save_wav
from utils.audio.align import mel2token_to_dur
from utils.audio.pitch_utils import denorm_f0, boundary2Interval, midi_to_hz, save_midi, \
    validate_pitch_and_itv, midi_melody_eval, melody_eval_pitch_and_itv
from utils.commons.tensor_utils import tensors_to_scalars
from utils.commons.ckpt_utils import load_ckpt
from utils.nn.model_utils import print_arch
from utils.commons.multiprocess_utils import MultiprocessManager
from utils.commons.dataset_utils import data_loader, BaseConcatDataset
from utils.audio.pitch_utils import midi_onset_eval, midi_offset_eval, midi_pitch_eval
from utils.commons.multiprocess_utils import multiprocess_run_tqdm
from utils.commons.losses import sigmoid_focal_loss
# from utils.commons.gpu_mem_track import MemTracker

from tasks.tts.speech_base import SpeechBaseTask
from research.singtech.te_dataset import TEDataset
from research.singtech.modules.te import TechExtractor
# from research.singtech.modules.te_wn import TechExtractor as TechExtractorWN

# plt.rcParams['font.sans-serif'] = ['SimHei']
# plt.rcParams['axes.unicode_minus'] = False

# gpu_tracker = MemTracker()


def f0_to_figure(f0_gt, f0_cwt=None, f0_pred=None):
    fig = plt.figure(figsize=(12, 8))
    f0_gt = f0_gt.cpu().numpy()
    plt.plot(f0_gt, color='r', label='gt')
    if f0_cwt is not None:
        f0_cwt = f0_cwt.cpu().numpy()
        plt.plot(f0_cwt, color='b', label='ref')
    if f0_pred is not None:
        f0_pred = f0_pred.cpu().numpy()
        plt.plot(f0_pred, color='green', label='pred')
    plt.legend()
    return fig

class ImbalancedDatasetSampler(torch.utils.data.sampler.Sampler):
    """Samples elements randomly from a given list of indices for imbalanced dataset

    Arguments:
        indices: a list of indices
        num_samples: number of samples to draw
        callback_get_label: a callback-like function which takes two arguments - dataset and index
    """

    def __init__(self, dataset, labels=None, get_label_fn=None):
        # if indices is not provided, all elements in the dataset will be considered
        self.indices = list(range(len(dataset)))
        # define custom callback
        self.num_samples = len(self.indices)
        self.get_label_fn = get_label_fn
        # distribution of classes in the dataset
        df = pd.DataFrame()
        df["label"] = self._get_labels(dataset) if labels is None else labels
        df.index = self.indices
        df = df.sort_index()
        label_to_count = df["label"].value_counts()
        weights = 1.0 / label_to_count[df["label"]]
        self.weights = torch.DoubleTensor(weights.to_list())

    def _get_labels(self, dataset):
        indices = range(len(dataset))
        if self.get_label_fn != None:
            return [self.get_label_fn(id) for id in indices]
        elif getattr(dataset, 'get_label', None) is not None:
            return [dataset.get_label(id) for id in indices]
        elif isinstance(dataset, torch.utils.data.ConcatDataset):
            return [label for part in dataset.datasets for label in self._get_labels(part)]
        else:
            raise NotImplementedError

    def __iter__(self):
        return (self.indices[i] for i in torch.multinomial(self.weights, self.num_samples, replacement=True))

    def __len__(self):
        return self.num_samples

class TETask(SpeechBaseTask):
    def __init__(self, *args, **kwargs):
        super(SpeechBaseTask, self).__init__(*args, **kwargs)
        self.dataset_cls = TEDataset
        self.vocoder = None
        self.saving_result_pool = None
        self.saving_results_futures = None
        self.max_tokens, self.max_sentences, \
            self.max_valid_tokens, self.max_valid_sentences = parse_dataset_configs()
        seed_everything(hparams['seed'])

        # UserWarning: No positive samples in targets, true positive value should be meaningless. Returning zero tensor in true positive score
        warnings.filterwarnings("ignore", category=UserWarning)

    @data_loader
    def train_dataloader(self):
        if hparams['train_sets'] != '':
            train_sets = hparams['train_sets'].split("|")
            # check if all train_sets have the same spk map and dictionary
            binary_data_dir = hparams['binary_data_dir']
            file_to_cmp = ['phone_set.json']
            if os.path.exists(f'{binary_data_dir}/word_set.json'):
                file_to_cmp.append('word_set.json')
            if hparams['use_spk_id']:
                file_to_cmp.append('spk_map.json')
            for f in file_to_cmp:
                for ds_name in train_sets:
                    base_file = os.path.join(binary_data_dir, f)
                    ds_file = os.path.join(ds_name, f)
                    assert filecmp.cmp(base_file, ds_file), \
                        f'{f} in {ds_name} is not same with that in {binary_data_dir}.'
            train_dataset = BaseConcatDataset([
                self.dataset_cls(prefix='train', shuffle=True, data_dir=ds_name) for ds_name in train_sets])
        else:
            train_dataset = self.dataset_cls(prefix=hparams['train_set_name'], shuffle=True)

        if hparams.get('apply_weighted_sampler', True):
            print('| Applying weighted sampler.')
            return self.build_dataloader(train_dataset, False, self.max_tokens, self.max_sentences, sample_by_weight=True,
                                         endless=hparams['endless_ds'], pin_memory=hparams.get('pin_memory', False))
        else:
            return self.build_dataloader(train_dataset, True, self.max_tokens, self.max_sentences,
                                     endless=hparams['endless_ds'], pin_memory=hparams.get('pin_memory', False))

    def build_dataloader(self, dataset, shuffle, max_tokens=None, max_sentences=None, required_batch_size_multiple=-1,
                         endless=False, batch_by_size=True, pin_memory=False, sample_by_weight=False, ):
        devices_cnt = torch.cuda.device_count()
        if devices_cnt == 0:
            devices_cnt = 1
        if required_batch_size_multiple == -1:
            required_batch_size_multiple = devices_cnt

        def shuffle_batches(batches):
            np.random.shuffle(batches)
            return batches

        if max_tokens is not None:
            max_tokens *= devices_cnt
        if max_sentences is not None:
            max_sentences *= devices_cnt
        indices = dataset.ordered_indices()
        sampler = None
        if sample_by_weight:
            sampler = ImbalancedDatasetSampler(dataset)

        if batch_by_size:
            batch_sampler = utils.commons.dataset_utils.batch_by_size(
                indices, dataset.num_tokens, max_tokens=max_tokens, max_sentences=max_sentences,
                required_batch_size_multiple=required_batch_size_multiple,
            )
        else:
            batch_sampler = []
            for i in range(0, len(indices), max_sentences):
                batch_sampler.append(indices[i:i + max_sentences])

        if shuffle:
            batches = shuffle_batches(list(batch_sampler))
            if endless:
                batches = [b for _ in range(1000) for b in shuffle_batches(list(batch_sampler))]
        else:
            batches = batch_sampler
            if endless:
                batches = [b for _ in range(1000) for b in batches]
        num_workers = dataset.num_workers
        if self.trainer.use_ddp:
            num_replicas = dist.get_world_size()
            rank = dist.get_rank()
            batches = [x[rank::num_replicas] for x in batches if len(x) % num_replicas == 0]
        if sampler != None:
            return torch.utils.data.DataLoader(dataset,
                                               batch_size=max_sentences,
                                               sampler=sampler,
                                               collate_fn=dataset.collater,
                                               num_workers=num_workers,
                                               pin_memory=pin_memory)
        else:
            return torch.utils.data.DataLoader(dataset,
                                               collate_fn=dataset.collater,
                                               batch_sampler=batches,
                                               num_workers=num_workers,
                                               pin_memory=pin_memory)

    def build_model(self):
        self.build_tts_model()
        if hparams['load_ckpt'] != '':
            load_ckpt(self.model, hparams['load_ckpt'])
        print_arch(self.model)
        return self.model

    def build_tts_model(self):
        model_name = hparams.get('model', None)
        self.model = TechExtractor(hparams)

    def _training_step(self, sample, batch_idx, _):
        loss_output, _ = self.run_model(sample)
        total_loss = sum([v for v in loss_output.values() if isinstance(v, torch.Tensor) and v.requires_grad])
        loss_output['batch_size'] = sample['nsamples']
        return total_loss, loss_output

    def run_model(self, sample, infer=False):
        mel = sample['mels']
        pitch_coarse = sample['pitch_coarse']
        uv = sample['uv'].long()
        mel_nonpadding = sample['mel_nonpadding']
        ph_bd = sample['ph_bd']
        breathiness = sample.get('breathiness', None)
        energy = sample.get('energy', None)
        zcr = sample.get('zcr', None)
        variance = {'breathiness': breathiness, 'energy': energy, 'zcr': zcr}

        output = self.model(mel=mel, ph_bd=ph_bd, pitch=pitch_coarse, uv=uv, variance=variance,
                            non_padding=mel_nonpadding, train=self.model.training and not infer)
        losses = {}
        if not infer:
            techs = sample['techs']
            tech_ids = sample['tech_ids']
            if hparams.get('apply_tech_group_loss', False) and tech_ids is not None:
                self.add_tech_group_loss(output['tech_logits'], techs, tech_ids, losses, sample['tech_mask'])
            else:
                self.add_tech_loss(output['tech_logits'], techs, losses, sample['tech_mask'])
        return losses, output
        
    def add_tech_group_loss(self, tech_logits, techs, tech_ids, losses, tech_mask):
        bsz, T, num_techs = tech_logits.shape
        techs = techs.float()
        tech_losses = F.binary_cross_entropy_with_logits(tech_logits, techs, reduction='none')
        group_mask = torch.zeros((bsz, num_techs), dtype=torch.bool, device=tech_logits.device)
        for b_idx, ids in enumerate(tech_ids):
            group_mask[b_idx, ids] = True
        mask = tech_mask.unsqueeze(-1) & group_mask.unsqueeze(1)
        tech_losses = (tech_losses * mask).sum((0, 1)) / tech_mask.sum().clamp_min(1)
        lambda_tech = hparams.get('lambda_tech', 1.0)
        lambdas_tech = hparams.get('lambdas_tech', '')
        if lambdas_tech != '' and '-' in lambdas_tech:
            lambda_tech = [float(i) for i in lambdas_tech.split('-')]
            assert len(lambda_tech) == hparams.get('tech_num', 6), f"{len(lambda_tech)} {hparams.get('tech_num', 6)}"
        else:
            lambda_tech = [lambda_tech for _ in range(hparams.get('tech_num', 6))]
        losses['breathe'] = tech_losses[0] * lambda_tech[0]
        losses['pharyngeal'] = tech_losses[1] * lambda_tech[1]
        losses['vibrato'] = tech_losses[2] * lambda_tech[2]
        losses['glissando'] = tech_losses[3] * lambda_tech[3]
        losses['mix'] = tech_losses[4] * lambda_tech[4]
        losses['falsetto'] = tech_losses[5] * lambda_tech[5]

    def add_tech_loss(self, tech_logits, techs, losses, tech_mask):
        bsz, T, num_techs = tech_logits.shape
        tech_losses = F.binary_cross_entropy_with_logits(tech_logits, techs.float(), reduction='none')  # [B, T, C]
        tech_losses = (tech_losses * tech_mask.unsqueeze(-1)).sum((0, 1)) / tech_mask.sum().clamp_min(1)    # [C]
        lambda_tech = hparams.get('lambda_tech', 1.0)
        lambdas_tech = hparams.get('lambdas_tech', '')
        if lambdas_tech != '' and '-' in lambdas_tech:
            lambda_tech = [float(i) for i in lambdas_tech.split('-')]
            assert len(lambda_tech) == hparams.get('tech_num', 6), f"{len(lambda_tech)} {hparams.get('tech_num', 6)}"
        else:
            lambda_tech = [lambda_tech for _ in range(hparams.get('tech_num', 6))]
        losses['breathe'] = tech_losses[0] * lambda_tech[0]
        losses['pharyngeal'] = tech_losses[1] * lambda_tech[1]
        losses['vibrato'] = tech_losses[2] * lambda_tech[2]
        losses['glissando'] = tech_losses[3] * lambda_tech[3]
        losses['mix'] = tech_losses[4] * lambda_tech[4]
        losses['falsetto'] = tech_losses[5] * lambda_tech[5]

        if hparams.get('tech_focal_loss', None) not in ['none', None, 0]:
            gamma = float(hparams.get('tech_focal_loss', None))
            focal_loss = sigmoid_focal_loss(
                tech_logits[tech_mask], techs.float()[tech_mask], alpha=-1, gamma=gamma, reduction='mean')
            losses['tech_fc'] = focal_loss * hparams.get('lambda_tech_focal', 1.0)

    def validation_start(self):
        # self.vocoder = get_vocoder_cls(hparams["vocoder"])()
        self.vocoder = None
        # torch.cuda.empty_cache()

    def validation_step(self, sample, batch_idx):
        outputs = {}
        outputs['losses'] = {}
        with torch.no_grad():
            outputs['losses'], model_out = self.run_model(sample, infer=False)
        outputs['total_loss'] = sum(outputs['losses'].values())
        outputs['nsamples'] = sample['nsamples']
        if batch_idx < hparams['num_valid_stats']:
            ph_bd = sample['ph_bd']
            techs = sample['techs']
            gt_f0 = denorm_f0(sample['f0'], sample["uv"])

            tech_probs = torch.sigmoid(model_out['tech_logits'])
            tech_pred = model_out['tech_pred']
            threshold = hparams.get('tech_threshold', 0.8)
            tech_names = ['breathe', 'pharyngeal', 'vibrato', 'glissando', 'mix', 'falsetto']
            outputs['metric_stats'] = self._validation_metric_stats(
                tech_probs, techs, sample['tech_mask'], threshold)

            if batch_idx < hparams['num_valid_plots']:
                n = int(sample['ph_counts'][0])
                t = int(sample['frame_counts'][0])
                for tech_idx, tech_name in enumerate(tech_names):
                    self.logger.add_figure(
                        f'tech_{tech_name}_{batch_idx}',
                        f0_tech_to_figure(gt_f0[0, :t].data.cpu().numpy(), ph_bd[0, :t].data.cpu().numpy(),
                                          tech_pred[0, :n, tech_idx].data.cpu().numpy(),
                                          techs[0, :n, tech_idx].data.cpu().numpy(),
                                          tech_probs[0, :n, tech_idx].data.cpu().numpy(),
                                          tech_name, fig_name=sample['item_name'][0]),
                        self.global_step)

            self.save_valid_result(sample, batch_idx, model_out)
        outputs = tensors_to_scalars(outputs)
        return outputs

    @classmethod
    def _validation_metric_stats(cls, probs, targets, mask, threshold):
        tech_names = ['breathe', 'pharyngeal', 'vibrato', 'glissando', 'mix', 'falsetto']
        stats = {}
        for pred, target, valid in zip(probs, targets, mask):
            pred, target = pred[valid], target[valid]
            if target.numel() == 0:
                continue
            names = [('tech', pred, target)] + [
                (name, pred[:, i], target[:, i]) for i, name in enumerate(tech_names)]
            for name, p, t in names:
                scores = cls._test_metrics(p, t, threshold)
                for short, metric in [('p', 'precision'), ('r', 'recall'), ('f', 'f1'),
                                      ('a', 'accuracy'), ('auroc', 'auroc')]:
                    score = scores[metric]
                    if not np.isnan(score):
                        value = stats.setdefault(f'{name}_{short}', [0.0, 0])
                        value[0] += score
                        value[1] += 1
        return stats

    def validation_end(self, outputs):
        names = ['tech', 'breathe', 'pharyngeal', 'vibrato', 'glissando', 'mix', 'falsetto']
        keys = [f'{name}_{metric}' for name in names for metric in ('p', 'r', 'f', 'a', 'auroc')]
        totals = {key: [0.0, 0] for key in keys}
        for output in outputs:
            if not output:
                continue
            for key, (score_sum, count) in output.get('metric_stats', {}).items():
                totals[key][0] += score_sum
                totals[key][1] += count
        if dist.is_available() and dist.is_initialized():
            tensor = torch.tensor([totals[key] for key in keys], dtype=torch.float64,
                                  device=next(self.parameters()).device)
            dist.all_reduce(tensor)
            totals = dict(zip(keys, tensor.cpu().tolist()))
        result = super(TETask, self).validation_end(outputs)
        for key, (score_sum, count) in totals.items():
            if count:
                result['tb_log'][f'val/{key}'] = round(score_sum / count, 4)
        return result

    def save_valid_result(self, sample, batch_idx, model_out):
        pass

    def test_start(self):
        self.saving_result_pool = MultiprocessManager(int(os.getenv('N_PROC', os.cpu_count())))
        self.saving_results_futures = []
        self.gen_dir = os.path.join(
            hparams['work_dir'], f'generated_{self.trainer.global_step}_{hparams["gen_dir_name"]}')
        os.makedirs(self.gen_dir, exist_ok=True)
        os.makedirs(f'{self.gen_dir}/plot', exist_ok=True)

    def test_step(self, sample, batch_idx):
        _, outputs = self.run_model(sample, infer=True)
        f0 = denorm_f0(sample['f0'], sample['uv'])
        probs = torch.sigmoid(outputs['tech_logits'])
        threshold = hparams.get('tech_threshold', 0.8)
        for i, item_name in enumerate(sample['item_name']):
            n, t = int(sample['ph_counts'][i]), int(sample['frame_counts'][i])
            self.saving_result_pool.add_job(self.save_result, args=[
                item_name, self.gen_dir, f0[i, :t].cpu(), sample['ph_bd'][i, :t].cpu(),
                sample['techs'][i, :n].cpu(), probs[i, :n].cpu(), outputs['tech_pred'][i, :n].cpu(),
                outputs['tech_logits'][i, :n].cpu(), threshold])
        return {}

    @staticmethod
    def _test_metrics(probs, target, threshold):
        scores = dict(precision=np.nan, recall=np.nan, f1=np.nan, accuracy=np.nan, auroc=np.nan)
        if torch.sum(target) > 0:
            scores['precision'] = float(binary_precision(probs, target, threshold))
            scores['recall'] = float(binary_recall(probs, target, threshold))
            scores['f1'] = float(binary_f1_score(probs, target, threshold))
            if torch.any(target == 0):
                scores['auroc'] = float(binary_auroc(probs, target))
        scores['accuracy'] = float(binary_accuracy(probs, target, threshold))
        return scores

    @staticmethod
    def save_result(item_name, gen_dir, gt_f0=None, ph_bd=None, tech_gt=None, tech_probs=None, tech_pred=None,
                    tech_logits=None, threshold=0.8):
        res = {'overall': TETask._test_metrics(tech_probs, tech_gt, threshold)}

        tech_names = ['breathe', 'pharyngeal', 'vibrato', 'glissando', 'mix', 'falsetto']
        for tech_idx, tech_name in enumerate(tech_names):
            res[tech_name] = TETask._test_metrics(tech_probs[:, tech_idx], tech_gt[:, tech_idx], threshold)

            fig = f0_tech_to_figure(gt_f0.numpy(), ph_bd.numpy(), tech_pred[:, tech_idx].numpy(), tech_gt[:, tech_idx].numpy(),
                                    tech_probs[:, tech_idx].numpy(), tech_name, fig_name=item_name,
                                    save_path=f'{gen_dir}/plot/{item_name}[{tech_name}].png')
            plt.close(fig)

        fields = item_name.split('#')
        voice = fields[1].split('-') if len(fields) > 1 else []
        if 'Tenor' in voice or 'Bass' in voice:
            gender = 'male'
        elif 'Alto' in voice or 'Soprano' in voice:
            gender = 'female'
        else:
            gender = None
        return gender, res

    def test_end(self, outputs):
        res_dict = {'male': [], 'female': [], 'overall': []}
        for r_id, r in tqdm(self.saving_result_pool.get_results(), total=len(self.saving_result_pool)):
            if r[0] in ('male', 'female'):
                res_dict[r[0]].append(r[1])
            res_dict['overall'].append(r[1])

        tech_names = ['overall', 'breathe', 'pharyngeal', 'vibrato', 'glissando', 'mix', 'falsetto']
        metric_names = ['precision', 'recall', 'f1', 'accuracy', 'auroc']
        for gender, res in res_dict.items():
            print("=" * 20 + f" {gender} " + "=" * 20)
            for tech_name in tech_names:
                scores = {}
                for metric in metric_names:
                    values = np.array([r[tech_name][metric] for r in res], dtype=float)
                    values = values[~np.isnan(values)]
                    scores[metric] = np.mean(values) if len(values) else np.nan
                print(f"{tech_name}: " + ", ".join(f"{metric}: {scores[metric]:.3f}" for metric in metric_names))


class TEODTask(TETask):
    def test_start(self):
        self.saving_result_pool = MultiprocessManager(int(os.getenv('N_PROC', os.cpu_count())))
        self.saving_results_futures = []
        self.gen_dir = os.path.join(
            hparams['work_dir'], f'generated_{self.trainer.global_step}_od_{hparams["gen_dir_name"]}')
        os.makedirs(self.gen_dir, exist_ok=True)
        os.makedirs(f'{self.gen_dir}/plot', exist_ok=True)

    def test_step(self, sample, batch_idx):
        _, outputs = self.run_model(sample, infer=True)
        f0 = denorm_f0(sample['f0'], sample['uv'])
        probs = torch.sigmoid(outputs['tech_logits'])
        threshold = hparams.get('tech_threshold', 0.8)
        for i, item_name in enumerate(sample['item_name']):
            n, t = int(sample['ph_counts'][i]), int(sample['frame_counts'][i])
            self.saving_result_pool.add_job(self.save_result, args=[
                item_name, self.gen_dir, f0[i, :t].cpu(), sample['ph'][i], sample['ph_bd'][i, :t].cpu(),
                None, probs[i, :n].cpu(), outputs['tech_pred'][i, :n].cpu(),
                outputs['tech_logits'][i, :n].cpu(), threshold])
        return {}

    @staticmethod
    def save_result(item_name, gen_dir, gt_f0=None, ph=None, ph_bd=None, tech_gt=None, tech_probs=None, tech_pred=None,
                    tech_logits=None, threshold=0.8):
        tech_names = 'breathe', 'pharyngeal', 'vibrato', 'glissando', 'mix', 'falsetto'
        for tech_idx, tech_name in enumerate(tech_names):
            print(item_name, tech_name)
            fig = f0_tech_txt_to_figure(gt_f0.numpy(), ph, ph_bd.numpy(), tech_pred[:, tech_idx].numpy(), None,
                                        tech_probs[:, tech_idx].numpy(), tech_name, fig_name=item_name,
                                        save_path=f'{gen_dir}/plot/{item_name}[{tech_name}].png')
            plt.close(fig)

    def test_end(self, outputs):
        pass


def bd_to_idxs(bd):
    # bd [T]
    idxs = []
    for idx in range(len(bd)):
        if bd[idx] == 1:
            idxs.append(idx)
    return idxs

def f0_tech_to_figure(f0_gt, ph_bd, tech_pred, tech_gt, tech_probs, tech_name, fig_name='', save_path=None):
    fig = plt.figure(figsize=(12, 8))
    plt.plot(f0_gt, color='r', label='gt f0')
    ph_idxs = [0] + bd_to_idxs(ph_bd) + [len(ph_bd)]
    t_pred = np.zeros(f0_gt.shape[0])
    t_gt = np.zeros(f0_gt.shape[0])
    t_logits = np.zeros(f0_gt.shape[0])
    # print('-'*40)
    # print('f0_gt.shape[0]', f0_gt.shape[0])
    # print('ph_idxs', ph_idxs)
    for i in range(len(ph_idxs)-1):
        t_pred[ph_idxs[i]: ph_idxs[i + 1]] = tech_pred[i] * 200
        t_gt[ph_idxs[i]: ph_idxs[i + 1]] = tech_gt[i] * 200
        t_logits[ph_idxs[i]: ph_idxs[i + 1]] = tech_probs[i] * 200
    plt.plot(t_gt, color='blue', label=f"gt {tech_name}")
    plt.plot(t_pred, color='green', label=f"pred {tech_name}")
    plt.plot(t_logits, color='orange', label=f"logits {tech_name}")
    plt.title(fig_name)
    plt.legend()
    if save_path is not None:
        plt.savefig(save_path, format='png')
    return fig

def f0_tech_txt_to_figure(f0_gt, ph, ph_bd, tech_pred, tech_gt, tech_probs, tech_name, fig_name='', save_path=None):
    fig = plt.figure(figsize=(12, 8))
    plt.plot(f0_gt, color='r', label='gt f0')
    ph_idxs = [0] + bd_to_idxs(ph_bd) + [len(ph_bd)]
    t_pred = np.zeros(f0_gt.shape[0])
    t_logits = np.zeros(f0_gt.shape[0])
    # print('-'*40)
    # print('f0_gt.shape[0]', f0_gt.shape[0])
    # print('ph_idxs', ph_idxs)
    for i in range(len(ph_idxs) - 1):
        shift = (i % 8) + 1
        if ph != "":
            plt.text(ph_idxs[i], shift * 4, ph[i])
            plt.vlines(ph_idxs[i], 0, 40, colors='b')
        t_pred[ph_idxs[i]: ph_idxs[i + 1]] = tech_pred[i] * 200
        t_logits[ph_idxs[i]: ph_idxs[i + 1]] = tech_probs[i] * 200
    plt.plot(t_pred, color='green', label=f"pred {tech_name}")
    plt.plot(t_logits, color='orange', label=f"logits {tech_name}")
    plt.title(fig_name)
    plt.legend()
    if save_path is not None:
        plt.savefig(save_path, format='png')
    return fig

