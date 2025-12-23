import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

def compute_supervised_loss(output, label, dataset, class_weights):
    CE_loss = nn.CrossEntropyLoss(weight=class_weights, reduction='none')

    logits = output['logits']
    logits = logits.transpose(1, 2).reshape(-1, dataset.num_classes)
    labels = label.reshape(-1)
    # Boolean mask of points that should be ignored
    ignored_bool = (labels == -1)
    #
    for ign_label in dataset.ignored_labels:
        ignored_bool = ignored_bool | (labels == ign_label)

    # Collect logits and labels that are not ignored
    valid_idx = ignored_bool == -1
    valid_logits = logits[valid_idx, :]
    valid_labels_init = labels[valid_idx]
    
    # Reduce label values in the range of logit shape
    reducing_list = torch.arange(0, dataset.num_classes).long().to(logits.device)
    inserted_value = torch.zeros((1,)).long().to(logits.device)
    for ign_label in dataset.ignored_labels:
        reducing_list = torch.cat([reducing_list[:ign_label], inserted_value, reducing_list[ign_label:]], 0)
    valid_labels = torch.gather(reducing_list, 0, valid_labels_init)
    loss = CE_loss(valid_logits, valid_labels).mean()
    output['valid_logits'], output['valid_labels'] = valid_logits, valid_labels
    output['loss'] = loss
    return loss