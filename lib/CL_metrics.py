import numpy as np

def BWT(cl_conf_mat:np.ndarray):
    cl_conf_mat = cl_conf_mat.copy()
    last_row = cl_conf_mat[-1]
    if cl_conf_mat.shape[0]==cl_conf_mat.shape[1]:
        diag = np.diag(cl_conf_mat, k=0)
    else:
        diag = np.diag(cl_conf_mat, k=-1)
    return np.mean(last_row[:-1]-diag[:-1])

def final_acc(cl_conf_mat:np.ndarray):
    cl_conf_mat = cl_conf_mat.copy()
    return np.mean(cl_conf_mat[-1])

def learning_acc(cl_conf_mat:np.ndarray):
    cl_conf_mat = cl_conf_mat.copy()
    if cl_conf_mat.shape[0]==cl_conf_mat.shape[1]:
        diag = np.diag(cl_conf_mat, k=0)
    else:
        diag = np.diag(cl_conf_mat, k=-1)
    return np.mean(diag)

def FWT(cl_conf_mat:np.ndarray):
    cl_conf_mat = cl_conf_mat.copy()
    first_row = cl_conf_mat[0]
    first_diag = np.diag(cl_conf_mat, k=0)
    return np.mean(first_diag[1:]-first_row[1:])

def avg_forgetting(cl_conf_mat:np.ndarray, k=-1):
    
    cl_conf_mat = cl_conf_mat.copy()
    if k==-1:
        k = cl_conf_mat.shape[0]-1
    
    if k==0:
        return None
    
    column = cl_conf_mat[:k+1]
    for i in range(k):
        column[i] = column[i]-column[k]
        
    forgetting = np.max(column[:k], axis=0)
    return np.mean(forgetting)

def old_CL_metrics(cl_conf_mat:np.ndarray, dict_b=False, metric_name="acc"):
    cl_conf_mat = cl_conf_mat.copy()
    if not dict_b:
        return final_acc(cl_conf_mat), learning_acc(cl_conf_mat), BWT(cl_conf_mat), FWT(cl_conf_mat), avg_forgetting(cl_conf_mat)
    else:
        dict_ = {}
        dict_['average_'+metric_name] = final_acc(cl_conf_mat)
        dict_['learning_'+metric_name] = learning_acc(cl_conf_mat)
        dict_['BWT'+metric_name] = BWT(cl_conf_mat)
        dict_['FWT'+metric_name] = FWT(cl_conf_mat)
        dict_['avg_'+metric_name+'_forgetting'] = avg_forgetting(cl_conf_mat)
        return dict_

def CL_metrics(cl_conf_mat:np.ndarray, dict_b=False, metric_name="acc", train_task_index=None):
    if train_task_index is None:
        train_task_index = cl_conf_mat.shape[0]-1 
    
    cl_conf_mat = cl_conf_mat.copy()
    if not dict_b:
        return final_acc(cl_conf_mat[:train_task_index+2]), learning_acc(cl_conf_mat),\
            BWT(cl_conf_mat[:train_task_index+2, :train_task_index+1]),\
            FWT(cl_conf_mat[:train_task_index+2, :train_task_index+1]),\
            avg_forgetting(cl_conf_mat[:train_task_index+2, :train_task_index+1])
    else:
        dict_ = {}
        dict_['average_'+metric_name] = final_acc(cl_conf_mat[:train_task_index+2])
        dict_['learning_'+metric_name] = learning_acc(cl_conf_mat)
        dict_['BWT'+metric_name] = BWT(cl_conf_mat[:train_task_index+2, :train_task_index+1])
        dict_['FWT'+metric_name] = FWT(cl_conf_mat[:train_task_index+2, :train_task_index+1])
        dict_['avg_'+metric_name+'_forgetting'] = avg_forgetting(cl_conf_mat[:train_task_index+2, :train_task_index+1])
        return dict_


