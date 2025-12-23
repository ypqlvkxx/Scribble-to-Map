import os
from turtle import onrelease
import yaml
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam

import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import WandbLogger
from torchmetrics import ConfusionMatrix

from network.RandLANet import Network
from dataset.trainset import MarsRock
from network.evaluation import compute_iou
from pytorch_lightning.loggers import TensorBoardLogger
from network.loss_helper import compute_supervised_loss

def my_worker_init_fn(worker_id):
    np.random.seed(np.random.get_state()[1][0] + worker_id)

class LightningTrainer(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self._load_dataset_info()
        self.net = Network(self.config['model'])
        self.confusion_matrix = ConfusionMatrix(self.nclasses)
        self.best_miou = 0
        self.best_iou = np.zeros((self.nclasses-1,))

        self.save_hyperparameters('config')


    def forward(self, model, endpoints):
        output = model(endpoints)
        return output

    def training_step(self, batch, batch_idx):
        lr = self.trainer.optimizers[0].param_groups[0]['lr'] 
        self.log('learning_rate', lr, on_epoch=True, prog_bar=True)

        batch = self.batch_to_cuda(batch)
        input = batch
        label = input['labels']
        output = self(self.net, batch)
        #
        sup_loss = (
            compute_supervised_loss(
                output, 
                label, 
                self.train_dataset, 
                self.class_weights
                )
        )
        loss = sup_loss
        self.log('train_loss', loss, on_epoch=True, prog_bar=True)
        
        return loss

    def validation_step(self, batch, batch_idx):
        batch = self.batch_to_cuda(batch)
        input = batch
        fea = input['features']
        label = input['labels']
        output = self(self.net, batch)

        loss = (
            compute_supervised_loss(
            output,
            label, 
            self.val_dataset,
            self.val_class_weights
            ) 
        )
        self.log('val_loss', loss, on_epoch=True, prog_bar=True)

        valid_logits = output['valid_logits']
        valid_labels = output['valid_labels']
        
        self.confusion_matrix.update(valid_logits.argmax(1), valid_labels)
        

    def validation_epoch_end(self, outputs):
        iou, miou, matrix = compute_iou(self.confusion_matrix.compute(), self.val_class_weights, ignore_zero=False)
        #print(matrix)
        self.confusion_matrix.reset()
        self.log('val_miou', miou, on_epoch=True, prog_bar=True)
        if miou > self.best_miou:
            self.best_miou = miou
            self.best_iou = np.nan_to_num(iou) * 100
        self.log('val_best_miou', self.best_miou, on_epoch=True, prog_bar=True)
        print('val_best_miou' + str(self.best_miou))
        s = 'IoU:'

    def batch_to_cuda(self, batch):
        for key in batch:
                if type(batch[key]) is list:
                    for i in range(self.config['model']['num_layers']):
                        batch[key][i] = batch[key][i].cuda(non_blocking=True)
                else:
                    batch[key] = batch[key].cuda(non_blocking=True)
        return batch
    
    def configure_optimizers(self):
        optimizer = Adam(self.net.parameters(), **self.config['optimizer'])
        milestones = [180, 210, 250, 300, 420]
        
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.5, last_epoch=-1)
        optim_dict = {'optimizer': optimizer, 'lr_scheduler': scheduler}
        return optim_dict

    def setup(self, stage):
        self.train_dataset = MarsRock(split='train', config=self.config['dataset'])
        self.val_dataset = MarsRock(split='valid', config=self.config['dataset'])
        self.test_dataset = MarsRock(split='test', config=self.config['dataset'])
        self.class_weights = torch.from_numpy(self.train_dataset.get_class_weight()).float().cuda()
        self.val_class_weights = torch.from_numpy(self.val_dataset.get_class_weight()).float().cuda()

    def train_dataloader(self):
        return DataLoader(dataset=self.train_dataset, 
                batch_size=self.config['train_dataloader']['batch_size'],
                shuffle=self.config['train_dataloader']['shuffle'],
                num_workers=self.config['train_dataloader']['num_workers'],
                pin_memory=self.config['train_dataloader']['pin_memory'],
                worker_init_fn=my_worker_init_fn,
                collate_fn=self.train_dataset.collate_fn)

    def val_dataloader(self):
        return DataLoader(dataset=self.val_dataset, 
                batch_size=self.config['val_dataloader']['batch_size'],
                shuffle=self.config['val_dataloader']['shuffle'],
                num_workers=self.config['val_dataloader']['num_workers'],
                pin_memory=self.config['val_dataloader']['pin_memory'],
                worker_init_fn=my_worker_init_fn,
                collate_fn=self.val_dataset.collate_fn)

    def _load_dataset_info(self) -> None:
        dataset_config = self.config['dataset']
        self.nclasses = self.config['dataset']['numclass']
        self.unique_label = np.asarray(sorted(list(dataset_config['labels'].keys())))[1:] - 1
        self.unique_name = [dataset_config['labels'][x] for x in self.unique_label + 1]
        self.color_map = torch.zeros(self.nclasses, 3, device='cpu', requires_grad=False)

    def get_model_callback(self):
        dirpath = os.path.join(self.config['trainer']['default_root_dir'], self.config['logger']['project'])
        checkpoint = pl.callbacks.ModelCheckpoint(dirpath=dirpath, filename='{epoch}-{val_miou:.2f}',
                                                  monitor='val_miou', mode='max', save_top_k=3)
        return [checkpoint]


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_path', default='config/training.yaml')
    parser.add_argument('--dataset_config_path', default='config/datasetconfig.yaml')
    args = parser.parse_args()

    config =  yaml.safe_load(open(args.config_path, 'r'))
    config['dataset'].update(yaml.safe_load(open(args.dataset_config_path, 'r')))

    # 创建一个 TensorBoardLogger 实例，指定日志保存的路径  
    tensorboard_logger = TensorBoardLogger(
                                            save_dir=config['trainer']['default_root_dir'],
                                            name=config['logger']['name']) 

    model = LightningTrainer(config)

    CHECKPOINT_PATH = config['checkpoint']['path']
    if CHECKPOINT_PATH is not None and os.path.isfile(CHECKPOINT_PATH):
        Trainer(logger=tensorboard_logger,
                callbacks=model.get_model_callback(),
                resume_from_checkpoint = CHECKPOINT_PATH,
                **config['trainer']).fit(model)
    else:
        Trainer(logger=tensorboard_logger,
                callbacks=model.get_model_callback(),
                **config['trainer']).fit(model)

    