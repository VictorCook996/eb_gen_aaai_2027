import torch
import numpy as np
from lib import config
from lib.sparse_mat_hopfield_model import SparseMatHopNetAvl
from lib.w_init import *

def class_predicted_proportion(conf_mat, c):
    return np.sum(conf_mat[:,c])/np.sum(conf_mat)
def conf_mat_acc(conf_mat):
    return np.sum(np.diag(conf_mat))/np.sum(conf_mat)

def input_error_metric(model:SparseMatHopNetAvl, x_batch:torch.Tensor):
    end_input = model.get_input_state().detach().clone()
    return torch.sum((end_input.flatten(1) - x_batch.flatten(1))**2).item()/max(model.get_nb_free_input(), 1)
    # return torch.sum((end_input - x_batch.view(-1, model.get_input_dim()))**2).item()/max(model.get_nb_free_input(), 1)



def predict_batch(model:SparseMatHopNetAvl, x_batch, dynamics=None, clamp="hard", y_batch=None, return_dict=False):
    """
    Compute the softmax prediction probabilities for a given data batch.

    Args:
        model: EnergyBasedModel
        x_batch: Batch of input tensors
        dynamics: Dictionary containing the keyword arguments
            for the relaxation dynamics on u

    Returns:
        Softmax classification probabilities for the given data batch
    """
    # Initialize the neural state variables
    model.set_C_target(y_batch)
    model.set_input_target(None)
    model.set_input(x_batch, clamp=clamp)
    output = model(None, dynamics=dynamics)
    start_input = model.start_input.clone().detach()
    end_input = model.end_input.clone().detach()

    if return_dict:
        return {"output":output.clone().detach(), "output_target":y_batch, "input_target":x_batch, "start_input":start_input, "end_input":end_input}

    return torch.nn.functional.softmax(output, dim=1)


def test(model:SparseMatHopNetAvl, test_loader, dynamics=None, return_dict=False,
          damage_func:callable=lambda x:x, feature_extractor:torch.nn.Module=None,
          clamp:str="hard"):
    """
    Evaluate prediction accuracy of an energy-based model on a given test set.

    Args:
        model: EnergyBasedModel
        test_loader: Dataloader containing the test dataset
        dynamics: Dictionary containing the keyword arguments
            for the relaxation dynamics on u

    Returns:
        Test accuracy
        Mean energy of the model per batch
    """

    if dynamics is None:
        dynamics = model.dynamics

    test_E, correct, total = 0.0, 0.0, 0.0
    predicted_classes = []
    actual_classes = []
    conf_mat=np.zeros((model.dimensions[-1],model.dimensions[-1])) # confusion matrix: lines: labels, columns: predictions
    assert len(test_loader) > 0

    accumulated_input_error = 0.0
    # print("inside test func")
    import time
    start_batch_load_time = time.time()
    loop_start_time = time.time()
    for step, batch in enumerate(test_loader):
        end_batch_load_time = time.time()
        # print("batch {} loading time: {}".format(step, end_batch_load_time-start_batch_load_time))
        # Prepare the new batch
        start_batch_test_time = time.time()
        #TOREMOVE
        # if step == 3:
        #     break

        x_batch, y_batch = batch[0].to(config.device, non_blocking=True), batch[1].to(config.device, non_blocking=True)

        # if hasattr(model, "prepare_batch"):

        with torch.no_grad():
            if feature_extractor is not None:
                x_batch = feature_extractor(x_batch)

            x_batch, y_batch = model.prepare_batch(x_batch, y_batch)

        # The final batch of a dataset might be truncated, in which case we pad it with itself to give it the regular batch_size, which avoids problems down the line

        damaged_x_batch = damage_func(x_batch)
        # Extract prediction as the output unit with the strongest activity
        _dict = predict_batch(model, damaged_x_batch, dynamics=dynamics, return_dict=True, clamp=clamp)
        prediction = torch.argmax(_dict["output"], 1)
        if len(y_batch.shape)==2:
            labels = y_batch.argmax(dim=1)
        else:
            labels = y_batch
        actual_classes = np.concatenate((actual_classes, labels.detach().cpu().numpy()), axis=0).astype(int)
        predicted_classes= np.concatenate((predicted_classes, prediction.detach().cpu().numpy()), axis=0).astype(int)

        accumulated_input_error += torch.sum((_dict['end_input'] - x_batch.view(-1, model.get_input_dim()))**2).item()/max(model.get_nb_free_input(), 1)

        with torch.no_grad():
            # Compute test batch accuracy, energy and store number of seen batches
            correct += float(torch.sum(prediction == labels))
            test_E += float(torch.sum(model.E))
            total += x_batch.size(0)

        end_batch_test_time = time.time()
        # print("batch {} testing time: {} vs full time: {}".format(step, end_batch_test_time-start_batch_test_time, end_batch_test_time - start_batch_load_time))
        start_batch_load_time = time.time()
    loop_end_time = time.time()

    # print("3 step loop lasted: {}, avg per-step duration: {}".format(loop_end_time-loop_start_time, (loop_end_time-loop_start_time)/3))


    if return_dict:
        for label, pred in zip(actual_classes, predicted_classes):
            conf_mat[label,pred]+=1
        #print("conf_mat", conf_mat)
        return {"class_accuracy": conf_mat_acc(conf_mat), "mean_energy": test_E / total, "confusion_matrix": conf_mat,
                "input_error": accumulated_input_error / len(test_loader)}
    return correct / total, test_E / total
