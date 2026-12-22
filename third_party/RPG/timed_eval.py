# Copyright (c) Meta Platforms, Inc. and affiliates.
# Local timed evaluation helper for checkpoint-only experiments.

import argparse
import os
import time
import json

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

import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='RPG', help='Model name')
    parser.add_argument('--dataset', type=str, default='AmazonReviews2014', help='Dataset name')
    parser.add_argument('--checkpoint', type=str, required=True, help='Checkpoint path')
    return parser.parse_known_args()


if __name__ == '__main__':
    wall_start = time.perf_counter()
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

    t0 = time.perf_counter()
    raw_dataset = get_dataset(args.dataset)(config)
    split_datasets = raw_dataset.split()
    tokenizer = get_tokenizer(args.model)(config, raw_dataset)
    tokenized_test = tokenizer.tokenize({'test': split_datasets['test']})['test']
    data_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    model = get_model(args.model)(config, raw_dataset, tokenizer)
    model.load_state_dict(torch.load(args.checkpoint, map_location=config['device']))
    model_seconds = time.perf_counter() - t0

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

    t0 = time.perf_counter()
    test_results = trainer.evaluate(test_dataloader)
    eval_seconds = time.perf_counter() - t0

    timing = {
        'data_seconds': data_seconds,
        'model_seconds': model_seconds,
        'eval_seconds': eval_seconds,
        'total_seconds': time.perf_counter() - wall_start,
        'cloud_score_mode': config.get('cloud_score_mode', 'max'),
        'living_policy': config.get('living_policy', 'static'),
        'living_version_digits': config.get('living_version_digits', None),
    }
    logger(f'Test Results: {test_results}')
    logger(f'Timing: {json.dumps(timing, sort_keys=True)}')
    trainer.end()
