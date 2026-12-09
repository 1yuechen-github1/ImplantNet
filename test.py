import os
import argparse

from dataset import get_implant_dataset, get_region_dataset
from engine import Engine
from model import UNet


def get_args_parser():
    parser = argparse.ArgumentParser('', add_help=False)
    parser.add_argument('--results_dir', type=str, default='./results')
    parser.add_argument('--dataset_dir', type=str, default='./ImplantData/datasets/ImplantGeneration/2_UP')
    parser.add_argument('--task', type=str, default='ImplantGeneration_UNet_2_UP')

    return parser


def main(args) :
    
    test_ds = get_implant_dataset(data_dir=args.dataset_dir, is_train=False)
    
    model = UNet()
    
    engine = Engine(
        model = model,
        results_dir = args.results_dir,
    )

    engine.load_state_dict(os.path.join(args.results_dir, "weight", "best.pt"))
    engine.inference(test_dataset=test_ds)


if __name__ == "__main__" :
    
    parser = argparse.ArgumentParser('', parents=[get_args_parser()])
    args = parser.parse_args()
    
    args.results_dir = os.path.join(args.results_dir, args.task)
    os.makedirs(args.results_dir, exist_ok=True)
    
    main(args)
