from lib import config
from .flags_dataclass import InterLink, SelfLink, InType, OutType
from .weights import HopfieldWeights, CarvedSparseMatWeights

from scipy.optimize import minimize_scalar


def obj_func(nb_obj:int, hidden_size, hidden_nb, archi_type, input_dim:int, output_dim:int,
             input_type:InType=InType.EXT|InType.FULL, output_type:OutType=OutType.INT|OutType.FULL,
             self_type:str="dense", self_args:dict={}, inter_type:str="small", inter_args:dict={},
             group_sizes:list[int]=[], *args, **kwargs
             ):
    if group_sizes == []:
        group_sizes = [hidden_size//hidden_nb]*(hidden_nb-1) + [hidden_size - (hidden_size//hidden_nb)*(hidden_nb-1)]

    nb_param = CarvedSparseMatWeights.approx_number_of_params(group_sizes=group_sizes, archi_type=archi_type,
                                                   input_dim=input_dim, output_dim=output_dim,
                                                   input_type=input_type, output_type=output_type,
                                                   self_type=self_type, self_args=self_args,
                                                   inter_type=inter_type, inter_args=inter_args,
                                                   *args, **kwargs)

    return abs(nb_param-nb_obj)


def minimize_weight_nb_diff(nb_obj:int, hidden_nb, archi_type, input_dim:int, output_dim:int,
                            input_type:InType=InType.EXT|InType.FULL, output_type:OutType=OutType.INT|OutType.FULL,
                            self_type:SelfLink=SelfLink.DENSE, self_args:dict={}, inter_type:InterLink=InterLink.SMALL, inter_args:dict={}):



    if (input_dim >= 784 and ((InType.SOFT in input_type) or (InType.NONE in input_type) or (InType.INT in input_type))):
        if (archi_type in ["recurrent"]) and (self_type in [SelfLink.SPARSE]):
            if not self_type in [SelfLink.SPARSE]:
                raise ValueError("Only sparse self connections are supported for recurrent architecture with soft input")
            group_sizes, hidden_nb = [], 1
            bounds=(0, 1)
            hidden_size = input_dim + output_dim

            objective_lambda = lambda x: obj_func(nb_obj=nb_obj, hidden_size=hidden_size, hidden_nb=hidden_nb, archi_type=archi_type,
                                             input_dim=input_dim, output_dim=output_dim, input_type=input_type, output_type=output_type,
                                             self_type=self_type, self_args={"frac":x}, inter_type=inter_type, inter_args=inter_args,
                                             group_sizes=group_sizes)

        elif (archi_type in ["clustered"]) and (inter_type in [InterLink.SPARSE, InterLink.SMALL, InterLink.DENSE]):
            bounds=(0, 1)
            hidden_size = input_dim + output_dim
            objective_lambda = lambda x: obj_func(nb_obj=nb_obj, hidden_size=hidden_size, hidden_nb=hidden_nb, archi_type=archi_type,
                                             input_dim=input_dim, output_dim=output_dim, input_type=input_type, output_type=output_type,
                                             self_type=self_type, self_args=self_args, inter_type=inter_type, inter_args={"frac":x})

        elif (archi_type in ["layered", "layered_recurrent"]):

            if archi_type == "layered_recurrent": empty_first_block=True
            else: empty_first_block=False
            bounds = (0,nb_obj)
            objective_lambda = lambda x: obj_func(nb_obj=nb_obj, hidden_size=None, hidden_nb=None, archi_type=archi_type,
                                             input_dim=input_dim, output_dim=output_dim, input_type=input_type, output_type=output_type,
                                             self_type=self_type, self_args=self_args, inter_type=inter_type, inter_args=inter_args,
                                             group_sizes= [input_dim] + [x//hidden_nb]*(hidden_nb-1) + [x - (x//hidden_nb)*(hidden_nb-1)],
                                             empty_first_block=empty_first_block)

        else:
            raise NotImplementedError("{}".format(archi_type))

    else:
        bounds = (0,nb_obj)
        objective_lambda = lambda x: obj_func(nb_obj=nb_obj, hidden_size=x, hidden_nb=hidden_nb, archi_type=archi_type,
                                         input_dim=input_dim, output_dim=output_dim, input_type=input_type, output_type=output_type,
                                         self_type=self_type, self_args=self_args, inter_type=inter_type, inter_args=inter_args)

    res = minimize_scalar(objective_lambda, bounds=bounds, method='bounded',
                          # options={'maxiter': 200}
                          )

    if res.success:
        return res
    else:
        raise RuntimeError("Closest param number search failed")


def make_sparsemat_model_from_size(full_size, hidden_nb, archi_type, input_dim:int, output_dim:int,
                         input_type:list[str]|str=["ext","full"], output_type:list[str]|str=["int","full"],
                         self_type:str="dense", self_args:dict={}, inter_type:str="small", inter_args:dict={},
                         w_init_type:str="uniform", w_init_var:str="kaiming", device=config.device):

    input_type = InType.from_names(input_type)
    output_type = OutType.from_names(output_type)
    self_type = SelfLink.from_names(self_type)
    inter_type = InterLink.from_names(inter_type)

    res = minimize_weight_nb_diff(nb_obj=full_size, hidden_nb=hidden_nb, archi_type=archi_type,
                            input_dim=input_dim, output_dim=output_dim, input_type=input_type, output_type=output_type,
                            self_type=self_type, self_args=self_args, inter_type=inter_type, inter_args=inter_args)

    print("res:", res)
    print("alleged param nb differnece to objective: ", res.fun)

    group_sizes = []
    if (input_dim >= 784 and ((InType.SOFT in input_type) or (InType.NONE in input_type) or (InType.INT in input_type))):
        if (archi_type in ["recurrent"]) and (self_type in [SelfLink.SPARSE]):
            hidden_nb = 1
            hidden_size = input_dim + output_dim
            self_args={"frac":res.x}

        elif (archi_type in ["clustered"]) and (inter_type in [InterLink.SPARSE, InterLink.SMALL, InterLink.DENSE]):
            hidden_size = input_dim + output_dim
            inter_args={"frac":res.x}

        elif archi_type in ["layered", "layered_recurrent"]:
            hidden_size = int(res.x)
            group_sizes=[input_dim] + [hidden_size//hidden_nb]*(hidden_nb-1) + [hidden_size - (hidden_size//hidden_nb)*(hidden_nb-1)]
    else:
        hidden_size = int(res.x)

    if group_sizes == []:
        group_sizes = [hidden_size//hidden_nb]*(hidden_nb-1) + [hidden_size - (hidden_size//hidden_nb)*(hidden_nb-1)]

    print("alleged group sizes:", group_sizes)
    weight_init = CarvedSparseMatWeights(group_sizes, archi_type=archi_type,
                                         input_dim=input_dim, output_dim=output_dim,
                                         self_type=self_type, inter_type=inter_type,
                                         self_args=self_args, inter_args=inter_args,
                                         input_type=input_type, output_type=output_type,
                                         w_init_type=w_init_type, w_init_var=w_init_var,
                                         device=device)


    print("objective miss:", res.fun," actual nb:", weight_init.get_param_number(), " objective nb:", full_size)
    return weight_init


from .weights import *
