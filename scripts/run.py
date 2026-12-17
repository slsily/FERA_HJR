#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    ：run.py
@Author  ：Keyu Chen
@mail    : chenkeyu7777@gmail.com
@Date    ：2023/10/4
@source  ：This project is modified from <https://github.com/trust-ai/SafeBench>
"""

import json
import os.path as osp
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

import torch 

from frea.util.run_util import load_config
from frea.util.torch_util import set_seed, set_torch_variable


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='log')
    parser.add_argument('--ROOT_DIR', type=str, default=osp.abspath(osp.dirname(osp.dirname(osp.realpath(__file__)))))

    parser.add_argument('--CBV_selection', '-CBV', type=str, default='rule-based', choices=['rule-based', 'attention-based'])
    parser.add_argument('--auto_ego', action='store_true')
    parser.add_argument('--viz_route', '-vr', action='store_true')
    parser.add_argument('--mode', '-m', type=str, default='eval', choices=['train_agent', 'train_scenario', 'eval', 'collect_feasibility_data'])
    parser.add_argument('--eval_mode', '-em', type=str, default='analysis', choices=['analysis', 'render'])
    parser.add_argument('--eval_obj', '-eo', type=str, default='cbv', choices=['cbv', 'ego'])
    parser.add_argument('--agent_cfg', nargs='*', type=str, default='expert.yaml')
    parser.add_argument('--pretrain_ego', '-pre_ego', type=str, default='expert', choices=['expert', 'plant'])
    parser.add_argument('--pretrain_cbv', '-pre_cbv', type=str, default='standard', choices=['ppo', 'standard', 'fppo_adv', 'fppo_rs'])
    parser.add_argument('--scenario_cfg', nargs='*', type=str, default='standard_eval.yaml')
    parser.add_argument('--experiment_cfg', help='Optional scenario overrides from experiments/configs')
    parser.add_argument('--hjr_model_root', help='Directory containing the three HJR seed directories')
    parser.add_argument('--feasibility_cfg', nargs='*', type=str, default='HJR.yaml')

    parser.add_argument('--seed', '-s', type=int, default=0)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')   

    parser.add_argument('--num_scenario', '-ns', type=int, default=2, help='num of scenarios we run in one episode')
    parser.add_argument('--save_video', action='store_true')
    parser.add_argument('--spectator', '-sp', action='store_true', default=False)
    parser.add_argument('--frame_skip', '-fs', type=int, default=1, help='skip of frame in each step')
    parser.add_argument('--port', type=int, default=2000, help='port to communicate with carla')
    parser.add_argument('--tm_port', type=int, default=8000, help='traffic manager port')
    parser.add_argument('--fixed_delta_seconds', type=float, default=0.1)
    args = parser.parse_args()
    args_dict = vars(args)

    from frea.carla_runner import CarlaRunner

    err_list = []
    for agent_cfg in args.agent_cfg:
        for scenario_cfg in args.scenario_cfg:
            # set global parameters
            set_torch_variable(args.device)
            torch.set_num_threads(args.threads)
            set_seed(args.seed)

            # load agent config
            agent_config_path = osp.join(args.ROOT_DIR, 'frea/agent/config', agent_cfg)
            agent_config = load_config(agent_config_path)

            # load scenario config
            scenario_config_path = osp.join(args.ROOT_DIR, 'frea/scenario/config', scenario_cfg)
            scenario_config = load_config(scenario_config_path)
            if args.experiment_cfg:
                scenario_config.update(load_config(osp.join(args.ROOT_DIR, 'experiments/configs', args.experiment_cfg)))

            # load feasibility config
            feasibility_config_path = osp.join(args.ROOT_DIR, 'frea/feasibility/config', args.feasibility_cfg)
            feasibility_config = load_config(feasibility_config_path)
            feasibility_config.update(args_dict)
            if args.hjr_model_root:
                feasibility_config['model_path'] = osp.abspath(args.hjr_model_root)

            # eval_mode only works when evaluating
            if args.mode != 'eval':
                args.eval_mode = None
                args.save_video = False

            # only save video when the eval mode is 'render'
            if args.eval_mode != 'render':
                args.save_video = False

            # main entry with a selected mode
            agent_config.update(args_dict)
            scenario_config.update(args_dict)

            run_dir = None
            if scenario_config.get('hjr_consistency', False):
                if (args.mode != 'train_scenario' or scenario_config['policy_type'] != 'fppo_adv'
                        or not scenario_config['feasibility'] or feasibility_config['type'] != 'HJR'):
                    raise ValueError('HJR consistency requires train_scenario with fppo_adv and HJR')
                if feasibility_config['min_dis_threshold'] != 0.1:
                    raise ValueError('HJR consistency requires min_dis_threshold=0.1')
                feasibility_config['seed'] = 0
                # PPO auto-resumes from model_path. Never pick up a baseline or a previous run.
                run_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                run_dir = Path(args.ROOT_DIR).resolve() / 'runs' / 'hjr_consistency' / f'seed_{args.seed}' / run_id
                run_dir.mkdir(parents=True)
                scenario_config['output_dir'] = str(run_dir)
                scenario_config['model_path'] = str(run_dir / 'models')
                summary = {
                    'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=args.ROOT_DIR, text=True).strip(),
                    'command': [sys.executable, *sys.argv], 'status': 'running',
                    'scenario': scenario_config, 'hjr': feasibility_config, 'vh_boundary': 0.0,
                }

            runner = CarlaRunner(agent_config, scenario_config, feasibility_config)  # create the main runner

            # start running
            try:
                runner.run()
                if run_dir:
                    summary['status'] = 'completed'
            except:
                if run_dir:
                    summary.update(status='failed', error=traceback.format_exc())
                runner.close()
                traceback.print_exc()
                err_list.append([agent_cfg, scenario_cfg, traceback.format_exc()])
            finally:
                if run_dir:
                    summary['hjr_checkpoints'] = runner.feasibility_policy.ensemble_checkpoints
                    summary['completed_episodes'] = runner.completed_episodes
                    (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    for err in err_list:
        print(err[0], err[1], 'failed!')
        print(err[2])
