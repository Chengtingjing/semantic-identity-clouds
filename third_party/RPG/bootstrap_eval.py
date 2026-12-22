# Copyright (c) Meta Platforms, Inc. and affiliates.
# Local checkpoint-only evaluator with user-level bootstrap intervals.

import argparse
import json
import os
from collections import defaultdict, OrderedDict

import numpy as np
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from tqdm import tqdm

from genrec.utils import (
    get_config,
    init_seed,
    init_logger,
    init_device,
    get_dataset,
    get_tokenizer,
    get_model,
    get_trainer,
    parse_command_line_args,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='RPG', help='Model name')
    parser.add_argument('--dataset', type=str, default='AmazonReviews2014', help='Dataset name')
    parser.add_argument('--checkpoint', type=str, required=True, help='Checkpoint path')
    parser.add_argument('--bootstrap_samples', type=int, default=2000)
    parser.add_argument('--bootstrap_seed', type=int, default=2026)
    parser.add_argument('--output_json', type=str, required=True)
    parser.add_argument('--output_npz', type=str, default=None)
    return parser.parse_known_args()


def summarize_vectors(vectors, n_samples, seed):
    rng = np.random.default_rng(seed)
    n = len(next(iter(vectors.values())))
    sample_idx = rng.integers(0, n, size=(n_samples, n))
    summary = OrderedDict()
    for key, values in vectors.items():
        values = np.asarray(values, dtype=np.float64)
        boot = values[sample_idx].mean(axis=1)
        summary[key] = OrderedDict([
            ('mean', float(values.mean())),
            ('ci95_low', float(np.percentile(boot, 2.5))),
            ('ci95_high', float(np.percentile(boot, 97.5))),
            ('bootstrap_std', float(boot.std(ddof=1))),
        ])
    return summary


if __name__ == '__main__':
    args, unparsed_args = parse_args()
    command_line_configs = parse_command_line_args(unparsed_args)
    config = get_config(
        model_name=args.model,
        dataset_name=args.dataset,
        config_file=None,
        config_dict=command_line_configs,
    )
    config['device'], config['use_ddp'] = init_device()
    project_dir = os.path.join(
        config['tensorboard_log_dir'],
        config['dataset'],
        config['model'],
    )
    config['accelerator'] = Accelerator(log_with='tensorboard', project_dir=project_dir)

    init_seed(config['rand_seed'], config['reproducibility'])
    init_logger(config)
    logger = config['accelerator'].print
    logger(f'Device: {config["device"]}')

    raw_dataset = get_dataset(args.dataset)(config)
    split_datasets = raw_dataset.split()
    tokenizer = get_tokenizer(args.model)(config, raw_dataset)
    tokenized_test = tokenizer.tokenize({'test': split_datasets['test']})['test']

    model = get_model(args.model)(config, raw_dataset, tokenizer)
    model.load_state_dict(torch.load(args.checkpoint, map_location=config['device']))

    trainer = get_trainer(args.model)(config, model, tokenizer)
    test_dataloader = DataLoader(
        tokenized_test,
        batch_size=config['eval_batch_size'],
        shuffle=False,
        collate_fn=tokenizer.collate_fn['test'],
    )

    model, test_dataloader = config['accelerator'].prepare(model, test_dataloader)
    trainer.model = model
    trainer.model.generate_w_decoding_graph = True
    trainer.model.eval()

    all_vectors = defaultdict(list)
    for batch in tqdm(test_dataloader, total=len(test_dataloader), desc='Bootstrap eval - test'):
        with torch.no_grad():
            batch = {k: v.to(config['accelerator'].device) for k, v in batch.items()}
            if config['use_ddp']:
                preds = trainer.model.module.generate(batch, n_return_sequences=trainer.evaluator.maxk)
                if isinstance(preds, tuple):
                    preds, n_visited_items = preds
                    all_preds, all_labels, all_n_visited_items = config['accelerator'].gather_for_metrics(
                        (preds, batch['labels'], n_visited_items)
                    )
                    all_preds = (all_preds, all_n_visited_items)
                else:
                    all_preds, all_labels = config['accelerator'].gather_for_metrics((preds, batch['labels']))
                results = trainer.evaluator.calculate_metrics(all_preds, all_labels)
            else:
                preds = trainer.model.generate(batch, n_return_sequences=trainer.evaluator.maxk)
                results = trainer.evaluator.calculate_metrics(preds, batch['labels'])

            for key, value in results.items():
                all_vectors[key].append(value.detach().cpu())

    vectors = OrderedDict()
    for metric in config['metrics']:
        for k in config['topk']:
            key = f'{metric}@{k}'
            vectors[key] = torch.cat(all_vectors[key]).numpy()
    vectors['n_visited_items'] = torch.cat(all_vectors['n_visited_items']).view(-1).numpy()

    summary = summarize_vectors(vectors, args.bootstrap_samples, args.bootstrap_seed)
    payload = OrderedDict([
        ('n_examples', int(len(next(iter(vectors.values()))))),
        ('bootstrap_samples', int(args.bootstrap_samples)),
        ('bootstrap_seed', int(args.bootstrap_seed)),
        ('summary', summary),
    ])

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, 'w') as f:
        json.dump(payload, f, indent=2)
    if args.output_npz:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_npz)), exist_ok=True)
        np.savez_compressed(args.output_npz, **vectors)

    logger(f'Bootstrap Results: {json.dumps(payload)}')
    trainer.end()
