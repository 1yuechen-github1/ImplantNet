import os
import argparse

from dataset import get_implant_dataset, get_implant_dataset_pt
from engine import Engine
from model import UNet
from models.SegResNet import SegResNet


def get_args_parser():
    parser = argparse.ArgumentParser('', add_help=False)
    parser.add_argument('--results_dir', type=str, default='./results')
    parser.add_argument('--dataset_dir', type=str, default='./ImplantData/datasets/ImplantGeneration/2_UP')
    parser.add_argument('--task', type=str, default='ImplantGeneration_UNet_2_UP')
    parser.add_argument('--model', choices=['unet', 'segresnet'], default='unet')
    parser.add_argument('--pt_dir', type=str, default=None)
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Checkpoint path; defaults to results_dir/task/weight/best.pt')
    parser.add_argument('--num_workers', type=int, default=0)

    return parser


def main(args) :
    
    if args.pt_dir:
        test_ds = get_implant_dataset_pt(args.dataset_dir, args.pt_dir, is_train=False)
    else:
        test_ds = get_implant_dataset(data_dir=args.dataset_dir, is_train=False)
    
    model = UNet() if args.model == 'unet' else SegResNet()
    
    engine = Engine(
        model = model,
        results_dir = args.results_dir,
        num_workers = args.num_workers,
    )

    engine.load_state_dict(args.checkpoint or os.path.join(args.results_dir, "weight", "best.pt"))
    engine.inference(test_dataset=test_ds)


if __name__ == "__main__" :
    
    parser = argparse.ArgumentParser('', parents=[get_args_parser()])
    args = parser.parse_args()
    
    args.results_dir = os.path.join(args.results_dir, args.task)
    os.makedirs(args.results_dir, exist_ok=True)
    
    main(args)
