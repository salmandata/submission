import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt

from partial_ce_loss import PartialCrossEntropyLoss
from segmentation_model import SimpleSegmentationModel
from train import Trainer, create_data_loaders


class ExperimentRunner:
    
    def __init__(self, base_config):
        self.base_config = base_config
        self.results = []
        
    def run_experiment(self, config, experiment_name):
        print(f"\n{'='*60}")
        print(f"Running Experiment: {experiment_name}")
        print(f"{'='*60}")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        model = SimpleSegmentationModel(num_classes=config['num_classes'])
        model = model.to(device)
        
        train_loader, val_loader = create_data_loaders(
            image_dir=config['image_dir'],
            mask_dir=config['mask_dir'],
            image_list_file=config['image_list'],
            sampling_rate=config.get('sampling_rate', 0.01),
            sampling_strategy=config.get('sampling_strategy', 'random'),
            batch_size=config.get('batch_size', 4),
            use_point_labels=config.get('use_point_labels', True)
        )
        
        criterion = PartialCrossEntropyLoss(ignore_index=255)
        optimizer = optim.Adam(model.parameters(), lr=config.get('lr', 0.001))
        
        save_dir = Path(config.get('save_dir', './experiments')) / experiment_name
        save_dir.mkdir(parents=True, exist_ok=True)
        
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            num_classes=config['num_classes'],
            save_dir=str(save_dir)
        )
        
        num_epochs = config.get('epochs', 30)
        trainer.train(num_epochs=num_epochs, save_best=False)
        
        final_iou = trainer.val_ious[-1] if trainer.val_ious else 0.0
        final_loss = trainer.val_losses[-1] if trainer.val_losses else float('inf')
        
        result = {
            'experiment': experiment_name,
            'config': config,
            'final_iou': final_iou,
            'final_loss': final_loss,
            'best_iou': max(trainer.val_ious) if trainer.val_ious else 0.0
        }
        
        self.results.append(result)
        
        print(f"\nExperiment {experiment_name} completed:")
        print(f"  Final IoU: {final_iou:.4f}")
        print(f"  Best IoU: {result['best_iou']:.4f}")
        
        return result
    
    def save_results(self, output_file='experiment_results.json'):
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\nResults saved to {output_file}")
    
    def plot_results(self, output_file='experiment_comparison.png'):
        if not self.results:
            print("No results to plot")
            return
        
        experiments = [r['experiment'] for r in self.results]
        ious = [r['final_iou'] for r in self.results]
        best_ious = [r['best_iou'] for r in self.results]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].bar(range(len(experiments)), ious, alpha=0.7, label='Final IoU')
        axes[0].bar(range(len(experiments)), best_ious, alpha=0.7, label='Best IoU')
        axes[0].set_xticks(range(len(experiments)))
        axes[0].set_xticklabels(experiments, rotation=45, ha='right')
        axes[0].set_ylabel('IoU')
        axes[0].set_title('Experiment Comparison: IoU')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].barh(range(len(experiments)), best_ious, alpha=0.7)
        axes[1].set_yticks(range(len(experiments)))
        axes[1].set_yticklabels(experiments)
        axes[1].set_xlabel('Best IoU')
        axes[1].set_title('Best IoU by Experiment')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Plot saved to {output_file}")


def experiment_1_sampling_rate(base_config):
    print("\n" + "="*60)
    print("EXPERIMENT 1: Effect of Sampling Rate")
    print("="*60)
    print("Hypothesis: Lower sampling rates will result in lower performance.")
    print("Higher sampling rates should improve performance with diminishing returns.")
    
    sampling_rates = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2]
    
    runner = ExperimentRunner(base_config)
    
    for rate in sampling_rates:
        config = base_config.copy()
        config['sampling_rate'] = rate
        config['epochs'] = 30
        
        experiment_name = f"sampling_rate_{rate}"
        runner.run_experiment(config, experiment_name)
    
    runner.save_results('exp1_sampling_rate_results.json')
    runner.plot_results('exp1_sampling_rate_comparison.png')
    
    return runner.results


def experiment_2_sampling_strategy(base_config):
    print("\n" + "="*60)
    print("EXPERIMENT 2: Effect of Sampling Strategy")
    print("="*60)
    print("Hypothesis: Stratified and class-balanced sampling will outperform random sampling.")
    
    strategies = ['random', 'stratified', 'class_balanced']
    
    runner = ExperimentRunner(base_config)
    
    for strategy in strategies:
        config = base_config.copy()
        config['sampling_strategy'] = strategy
        config['sampling_rate'] = 0.01
        config['epochs'] = 30
        
        experiment_name = f"strategy_{strategy}"
        runner.run_experiment(config, experiment_name)
    
    runner.save_results('exp2_strategy_results.json')
    runner.plot_results('exp2_strategy_comparison.png')
    
    return runner.results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Run segmentation experiments')
    parser.add_argument('--image-dir', type=str, required=True)
    parser.add_argument('--mask-dir', type=str, required=True)
    parser.add_argument('--image-list', type=str, required=True)
    parser.add_argument('--num-classes', type=int, default=5)
    parser.add_argument('--experiment', type=str, 
                       choices=['all', 'sampling_rate', 'strategy'],
                       default='all')
    
    args = parser.parse_args()
    
    base_config = {
        'image_dir': args.image_dir,
        'mask_dir': args.mask_dir,
        'image_list': args.image_list,
        'num_classes': args.num_classes,
        'sampling_rate': 0.01,
        'sampling_strategy': 'random',
        'batch_size': 4,
        'lr': 0.001,
        'epochs': 30,
        'use_point_labels': True,
        'save_dir': './experiments'
    }
    
    if args.experiment == 'all':
        print("Running all experiments...")
        experiment_1_sampling_rate(base_config)
        experiment_2_sampling_strategy(base_config)
    elif args.experiment == 'sampling_rate':
        experiment_1_sampling_rate(base_config)
    elif args.experiment == 'strategy':
        experiment_2_sampling_strategy(base_config)
    
    print("\n" + "="*60)
    print("All experiments completed!")
    print("="*60)


if __name__ == '__main__':
    main()
