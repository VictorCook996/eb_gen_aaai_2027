import torch


class OldNaiveSelector:
    def __init__(
        self,
        class_list: list[int],
        final_sample_size: int = None,
    ):
        self.class_list = class_list
        self.class_number = len(class_list)
        self.max_class_index = max(class_list)

        self.input_sample_piles = [None for i in range(self.max_class_index+1)]
        self.output_sample_piles = [None for i in range(self.max_class_index+1)]
        self.energy_piles = [None for i in range(self.max_class_index+1)]

        self.empty_piles = True
        self.final_sample_size = final_sample_size

    def add(
        self,
        new_inputs: torch.Tensor,
        new_outputs: torch.Tensor,
        new_energies: torch.Tensor,
        **kwargs,
    ):
        new_labels = new_outputs.argmax(1)

        for c in new_labels.unique():

            class_inputs = new_inputs[new_labels == c]
            class_outputs = new_outputs[new_labels == c]
            class_energies = new_energies[new_labels == c]

            if self.input_sample_piles[c] is None:
                self.input_sample_piles[c] = class_inputs
                self.output_sample_piles[c] = class_outputs
                self.energy_piles[c] = class_energies
            else:
                self.input_sample_piles[c] = torch.cat(
                    [self.input_sample_piles[c], class_inputs], dim=0
                )
                self.output_sample_piles[c] = torch.cat(
                    [self.output_sample_piles[c], class_outputs], dim=0
                )
                self.energy_piles[c] = torch.cat(
                    [self.energy_piles[c], class_energies], dim=0
                )

        self.empty_piles = False
        if kwargs.get("debug", False):
            print(
                "class pile sizes: ", [len(pile) if pile is not None else None for pile in self.output_sample_piles]
            )



    def get(self, **kwargs):
        if kwargs.get("debug", False):
            print(
                "in NaiveSelector.get: ",
                torch.cat(
                    [
                        torch.argmax(class_outputs, dim=1).unique()
                        for class_outputs in self.output_sample_piles if class_outputs is not None
                    ]
                )
                .cpu()
                .numpy(),
            )
        input_samples, output_samples = (
            torch.cat([pile for pile in self.input_sample_piles if pile is not None], dim=0),
            torch.cat([pile for pile in self.output_sample_piles if pile is not None], dim=0),
        )

        perm = torch.randperm(n=self.final_sample_size)
        return input_samples[perm], output_samples[perm]


class NaiveSelector:
    def __init__(
        self,
        class_list: list[int],
        final_sample_size: int = None,
        policy: str = "random"
    ):
        super(NaiveSelector, self).__init__()

        self.class_list = class_list
        self.class_number = len(class_list)
        self.max_class_index = max(class_list)

        self.input_sample_pile = None
        self.output_sample_pile = None
        self.energy_pile = None
        self.empty_piles = True
        self.final_sample_size = final_sample_size


        assert policy in ["random", "fifo", "filo"], "invalid selector policy: {}, choose amongst [random, fifo, filo]".format(policy)
        self.policy = policy # in ["random", fifo, filo]



    def add(
        self,
        new_inputs: torch.Tensor,
        new_outputs: torch.Tensor,
        new_energies: torch.Tensor,
        **kwargs,
    ):

        if self.input_sample_pile is not None:
            current_pile_size = len(self.input_sample_pile)
        else:
            current_pile_size = 0


        if current_pile_size + len(new_inputs) < self.final_sample_size:
            if self.empty_piles:
                self.input_sample_pile = new_inputs
                self.output_sample_pile = new_outputs
                self.energy_pile = new_energies
            else:
                self.input_sample_pile = torch.cat(
                    [self.input_sample_pile, new_inputs], dim=0
                )
                self.output_sample_pile = torch.cat(
                    [self.output_sample_pile, new_outputs], dim=0
                )
                self.energy_pile = torch.cat(
                    [self.energy_pile, new_energies], dim=0
                )

        else:
            if self.policy == "random":
                indices = torch.randperm(current_pile_size + len(new_inputs))[:self.final_sample_size]
            elif self.policy == "fifo":
                indices = torch.arange(current_pile_size + len(new_inputs) - self.final_sample_size, current_pile_size + len(new_inputs))
            elif self.policy == "filo":
                indices = torch.arange(self.final_sample_size)
            else:
                raise ValueError(f"Unknown policy: {self.policy}")

            if self.empty_piles:
                self.input_sample_pile = new_inputs[indices]
                self.output_sample_pile = new_outputs[indices]
                self.energy_pile = new_energies[indices]
            else:
                self.input_sample_pile = torch.cat(
                    [self.input_sample_pile, new_inputs], dim=0
                )[indices]
                self.output_sample_pile = torch.cat(
                    [self.output_sample_pile, new_outputs], dim=0
                )[indices]
                self.energy_pile = torch.cat(
                    [self.energy_pile, new_energies], dim=0
                )[indices]

        self.empty_piles = False
        if kwargs.get("debug", False):
            print(
                "pile size: ", self.output_sample_pile
            )

        assert len(self.input_sample_pile) <= self.final_sample_size, f"current pile size of {len(self.input_sample_pile)} exceeds final sample size of {self.final_sample_size}"

        # Return true if all piles have been filled, else return false
        return len(self.input_sample_pile) == self.final_sample_size

    def get(self, **kwargs):
        if kwargs.get("debug", False):
            print(
                "in NaiveSelector.get: ",
                        torch.argmax(self.output_sample_pile, dim=1).unique().cpu().numpy(),
            )

        perm = torch.randperm(n=self.final_sample_size)
        return self.input_sample_pile[perm], self.output_sample_pile[perm]

class EnergyBasedSelector(NaiveSelector):
    def __init__(
        self,
        class_list: list[int],
        final_sample_size: int = None,
        mode="min",
    ):
        super(EnergyBasedSelector, self).__init__(class_list, final_sample_size)

        self.sample_fitness_pile = None
        self.mode = mode


    def add(
        self,
        new_inputs: torch.Tensor,
        new_outputs: torch.Tensor,
        new_energies: torch.Tensor,
        **kwargs,
    ):


        if self.mode == "min":
            new_fitnesses = -new_energies
        elif self.mode == "max":
            new_fitnesses = new_energies
        else: raise ValueError(f"Invalid mode: {self.mode}")

        if self.sample_fitness_pile is not None:
            current_pile_size = len(self.sample_fitness_pile)
        else:
            current_pile_size = 0


        if current_pile_size + len(new_inputs) < self.final_sample_size:
            if self.empty_piles:
                self.input_sample_pile = new_inputs
                self.output_sample_pile = new_outputs
                self.sample_fitness_pile = new_fitnesses
                self.energy_pile = new_energies
            else:
                self.input_sample_pile = torch.cat(
                    [self.input_sample_pile, new_inputs], dim=0
                )
                self.output_sample_pile = torch.cat(
                    [self.output_sample_pile, new_outputs], dim=0
                )
                self.sample_fitness_pile = torch.cat(
                    [self.sample_fitness_pile, new_fitnesses], dim=0
                )
                self.energy_pile = torch.cat(
                    [self.energy_pile, new_energies], dim=0
                )

        else:

            if self.policy == "random":
                indices = torch.randperm(current_pile_size + len(new_inputs))[:self.final_sample_size]
            elif self.policy == "fifo":
                indices = torch.arange(current_pile_size + len(new_inputs) - self.final_sample_size, current_pile_size + len(new_inputs))
            elif self.policy == "filo":
                indices = torch.arange(self.final_sample_size)
            else:
                raise ValueError(f"Unknown policy: {self.policy}")

            if self.empty_piles:
                self.sample_fitness_pile = new_fitnesses[indices]
            else:
                self.sample_fitness_pile = torch.cat(
                    [self.sample_fitness_pile, new_fitnesses], dim=0
                )[indices]

            fit_samples_indices = torch.argsort(
                self.sample_fitness_pile, dim=0, descending=True
            )[:self.final_sample_size]

            if self.empty_piles:
                self.input_sample_pile = new_inputs[fit_samples_indices]
                self.output_sample_pile = new_outputs[fit_samples_indices]
                self.energy_pile = new_energies[fit_samples_indices]
            else:
                self.input_sample_pile = torch.cat(
                    [self.input_sample_pile, new_inputs], dim=0
                )[fit_samples_indices]
                self.output_sample_pile = torch.cat(
                    [self.output_sample_pile, new_outputs], dim=0
                )[fit_samples_indices]
                self.energy_pile = torch.cat(
                    [self.energy_pile, new_energies], dim=0
                )[fit_samples_indices]

            self.sample_fitness_pile = self.sample_fitness_pile[
                fit_samples_indices
            ]
        self.empty_piles = False
        if kwargs.get("debug", False):
            print(
                "pile size: ", len(self.output_sample_pile)
            )

        assert len(self.input_sample_pile) <= self.final_sample_size, f"current pile size of {len(self.input_sample_pile)} exceeds final sample size of {self.final_sample_size}"


        # Return true if all piles have been filled, else return false
        return len(self.input_sample_pile) == self.final_sample_size

    def get(self, **kwargs):
        if kwargs.get("debug", False):
            print(
                "in EnergyBasedSelector.get: ",
                        torch.argmax(self.output_sample_pile, dim=1).unique().cpu().numpy(),
            )

        perm = torch.randperm(n=self.final_sample_size)
        return self.input_sample_pile[perm], self.output_sample_pile[perm]

class CertaintyBasedSelector(NaiveSelector):
    def __init__(
        self,
        class_list: list[int],
        final_sample_size: int = None,
        mode="min",
    ):
        super(CertaintyBasedSelector, self).__init__(class_list, final_sample_size)

        self.sample_fitness_pile = None
        self.mode = mode


    def add(
        self,
        new_inputs: torch.Tensor,
        new_outputs: torch.Tensor,
        new_energies: torch.Tensor,
        **kwargs,
    ):

        if self.mode == "min":
            new_fitnesses = entropy(new_outputs)
        elif self.mode == "max":
            new_fitnesses = -entropy(new_outputs)
        else: raise ValueError(f"Invalid mode: {self.mode}")

        if self.sample_fitness_pile is not None:
            current_pile_size = len(self.sample_fitness_pile)
        else:
            current_pile_size = 0


        if current_pile_size + len(new_inputs) < self.final_sample_size:
            if self.empty_piles:
                self.input_sample_pile = new_inputs
                self.output_sample_pile = new_outputs
                self.sample_fitness_pile = new_fitnesses
                self.energy_pile = new_energies
            else:
                self.input_sample_pile = torch.cat(
                    [self.input_sample_pile, new_inputs], dim=0
                )
                self.output_sample_pile = torch.cat(
                    [self.output_sample_pile, new_outputs], dim=0
                )
                self.sample_fitness_pile = torch.cat(
                    [self.sample_fitness_pile, new_fitnesses], dim=0
                )
                self.energy_pile = torch.cat(
                    [self.energy_pile, new_energies], dim=0
                )

        else:

            if self.policy == "random":
                indices = torch.randperm(current_pile_size + len(new_inputs))[:self.final_sample_size]
            elif self.policy == "fifo":
                indices = torch.arange(current_pile_size + len(new_inputs) - self.final_sample_size, current_pile_size + len(new_inputs))
            elif self.policy == "filo":
                indices = torch.arange(self.final_sample_size)
            else:
                raise ValueError(f"Unknown policy: {self.policy}")

            if self.empty_piles:
                self.sample_fitness_pile = new_fitnesses[indices]
            else:
                self.sample_fitness_pile = torch.cat(
                    [self.sample_fitness_pile, new_fitnesses], dim=0
                )[indices]

            fit_samples_indices = torch.argsort(
                self.sample_fitness_pile, dim=0, descending=True
            )[:self.final_sample_size]

            if self.empty_piles:
                self.input_sample_pile = new_inputs[fit_samples_indices]
                self.output_sample_pile = new_outputs[fit_samples_indices]
                self.energy_pile = new_energies[fit_samples_indices]
            else:
                self.input_sample_pile = torch.cat(
                    [self.input_sample_pile, new_inputs], dim=0
                )[fit_samples_indices]
                self.output_sample_pile = torch.cat(
                    [self.output_sample_pile, new_outputs], dim=0
                )[fit_samples_indices]
                self.energy_pile = torch.cat(
                    [self.energy_pile, new_energies], dim=0
                )[fit_samples_indices]

            self.sample_fitness_pile = self.sample_fitness_pile[
                fit_samples_indices
            ]
        self.empty_piles = False
        if kwargs.get("debug", False):
            print(
                "pile size: ", len(self.output_sample_pile)
            )

        assert len(self.input_sample_pile) <= self.final_sample_size, f"current pile size of {len(self.input_sample_pile)} exceeds final sample size of {self.final_sample_size}"


        # Return true if all piles have been filled, else return false
        return len(self.input_sample_pile) == self.final_sample_size

    def get(self, **kwargs):
        if kwargs.get("debug", False):
            print(
                "in CertaintyBasedSelector.get: ",
                        torch.argmax(self.output_sample_pile, dim=1).unique().cpu().numpy(),
            )

        perm = torch.randperm(n=self.final_sample_size)
        return self.input_sample_pile[perm], self.output_sample_pile[perm]

class ClassBalancedSelector:
    def __init__(
        self,
        class_list: list[int],
        max_pile_size: int = None,
    ):
        self.class_list = class_list
        self.class_number = len(class_list)
        self.max_class_index = max(class_list)

        self.input_sample_piles = [None for i in range(self.max_class_index+1)]
        self.output_sample_piles = [None for i in range(self.max_class_index+1)]
        self.energy_piles = [None for i in range(self.max_class_index+1)]

        self.empty_piles = True
        self.max_pile_size = max_pile_size

    def add(
        self,
        new_inputs: torch.Tensor,
        new_outputs: torch.Tensor,
        new_energies: torch.Tensor,
        **kwargs,
    ):
        max_pile_size = self.max_pile_size
        new_labels = new_outputs.argmax(1)

        for c in self.class_list:
            class_inputs = new_inputs[new_labels == c]
            class_outputs = new_outputs[new_labels == c]
            class_energies = new_energies[new_labels == c]

            if self.empty_piles:
                self.input_sample_piles[c] = class_inputs[-max_pile_size:]
                self.output_sample_piles[c] = class_outputs[-max_pile_size:]
                self.energy_piles[c] = class_energies[-max_pile_size:]
            else:
                self.input_sample_piles[c] = torch.cat(
                    [self.input_sample_piles[c], class_inputs], dim=0
                )[-max_pile_size:]
                self.output_sample_piles[c] = torch.cat(
                    [self.output_sample_piles[c], class_outputs], dim=0
                )[-max_pile_size:]
                self.energy_piles[c] = torch.cat(
                    [self.energy_piles[c], class_energies], dim=0
                )[-max_pile_size:]

        self.empty_piles = False
        if kwargs.get("debug", False):
            print(
                "class pile sizes: ", [len(pile) if pile is not None else None for pile in self.output_sample_piles]
            )


        # Return true if all piles have been filled, else return false
        return all(
            [
                len(sample_pile) == max_pile_size if sample_pile is not None else None
                for sample_pile in self.input_sample_piles
            ]
        )



    def get(self, **kwargs):
        if kwargs.get("debug", False):
            print(
                "in ClassBalancedSelector.get: ",
                torch.cat(
                    [
                        torch.argmax(class_outputs, dim=1).unique()
                        for class_outputs in self.output_sample_piles if class_outputs is not None
                    ]
                )
                .cpu()
                .numpy(),
            )
        input_samples, output_samples = (
            torch.cat([pile for pile in self.input_sample_piles if pile is not None], dim=0),
            torch.cat([pile for pile in self.output_sample_piles if pile is not None], dim=0),
        )
        perm = torch.randperm(n=len(output_samples))
        return input_samples[perm], output_samples[perm]


class FitnessBasedCBSelector(ClassBalancedSelector):
    def __init__(
        self,
        class_list: list[int],
        max_pile_size: int = None,
    ):
        super(FitnessBasedCBSelector, self).__init__(
            class_list, max_pile_size
        )
        self.sample_fitness_piles = [None for i in range(self.max_class_index+1)]

    def add(
        self,
        new_inputs: torch.Tensor,
        new_outputs: torch.Tensor,
        new_fitnesses: torch.Tensor,
        new_energies: torch.Tensor,
        **kwargs,
    ):

        max_pile_size = self.max_pile_size
        new_labels = new_outputs.argmax(1)

        for c in self.class_list:
            class_inputs = new_inputs[new_labels == c]
            class_outputs = new_outputs[new_labels == c]
            class_fitnesses = new_fitnesses[new_labels == c]
            class_energies = new_energies[new_labels == c]

            current_pile_size = len(self.sample_fitness_piles[c]) if self.sample_fitness_piles[c] is not None else 0

            if current_pile_size + len(class_fitnesses) < max_pile_size:
                if self.empty_piles:
                    self.input_sample_piles[c] = class_inputs
                    self.output_sample_piles[c] = class_outputs
                    self.sample_fitness_piles[c] = class_fitnesses
                    self.energy_piles[c] = class_energies
                else:
                    self.input_sample_piles[c] = torch.cat(
                        [self.input_sample_piles[c], class_inputs], dim=0
                    )
                    self.output_sample_piles[c] = torch.cat(
                        [self.output_sample_piles[c], class_outputs], dim=0
                    )
                    self.sample_fitness_piles[c] = torch.cat(
                        [self.sample_fitness_piles[c], class_fitnesses], dim=0
                    )
                    self.energy_piles[c] = torch.cat(
                        [self.energy_piles[c], class_energies], dim=0
                    )

            else:
                if self.empty_piles:
                    self.sample_fitness_piles[c] = class_fitnesses
                else:
                    self.sample_fitness_piles[c] = torch.cat(
                        [self.sample_fitness_piles[c], class_fitnesses], dim=0
                    )

                fit_samples_indices = torch.argsort(
                    self.sample_fitness_piles[c], dim=0, descending=True
                )[:max_pile_size]

                if self.empty_piles:
                    self.input_sample_piles[c] = class_inputs[fit_samples_indices]
                    self.output_sample_piles[c] = class_outputs[fit_samples_indices]
                    self.energy_piles[c] = class_energies[fit_samples_indices]
                else:
                    self.input_sample_piles[c] = torch.cat(
                        [self.input_sample_piles[c], class_inputs], dim=0
                    )[fit_samples_indices]
                    self.output_sample_piles[c] = torch.cat(
                        [self.output_sample_piles[c], class_outputs], dim=0
                    )[fit_samples_indices]
                    self.energy_piles[c] = torch.cat(
                        [self.energy_piles[c], class_energies], dim=0
                    )[fit_samples_indices]

                self.sample_fitness_piles[c] = self.sample_fitness_piles[c][
                    fit_samples_indices
                ]

        self.empty_piles = False
        if kwargs.get("debug", False):
            print(
                "class pile sizes: ", [len(pile) if pile is not None else None for pile in self.output_sample_piles]
            )


        # Return true if all piles have been filled, else return false
        return all(
            [
                len(sample_pile) == max_pile_size if sample_pile is not None else None
                for sample_pile in self.input_sample_piles
            ]
        )


class EnergyBasedCBSelector(ClassBalancedSelector):
    def __init__(
        self,
        class_list: list[int],
        max_pile_size: int = None,
        mode="min",
    ):
        super(EnergyBasedCBSelector, self).__init__(
            class_list, max_pile_size
        )
        self.sample_fitness_piles = [None for i in range(self.max_class_index+1)]
        self.mode = mode


    def add(
        self,
        new_inputs: torch.Tensor,
        new_outputs: torch.Tensor,
        new_energies: torch.Tensor,
        **kwargs,
    ):

        max_pile_size = self.max_pile_size

        # print("max_pile_size: ", max_pile_size)


        new_labels = new_outputs.argmax(1)

        if self.mode == "min":
            new_fitnesses = -new_energies
        elif self.mode == "max":
            new_fitnesses = new_energies

        for c in self.class_list:
            class_inputs = new_inputs[new_labels == c]
            class_outputs = new_outputs[new_labels == c]
            class_fitnesses = new_fitnesses[new_labels == c]
            class_energies = new_energies[new_labels == c]

            current_pile_size = len(self.sample_fitness_piles[c]) if self.sample_fitness_piles[c] is not None else 0

            if current_pile_size + len(class_inputs) < max_pile_size:
                if self.empty_piles:
                    self.input_sample_piles[c] = class_inputs
                    self.output_sample_piles[c] = class_outputs
                    self.sample_fitness_piles[c] = class_fitnesses
                    self.energy_piles[c] = class_energies
                else:
                    self.input_sample_piles[c] = torch.cat(
                        [self.input_sample_piles[c], class_inputs], dim=0
                    )
                    self.output_sample_piles[c] = torch.cat(
                        [self.output_sample_piles[c], class_outputs], dim=0
                    )
                    self.sample_fitness_piles[c] = torch.cat(
                        [self.sample_fitness_piles[c], class_fitnesses], dim=0
                    )
                    self.energy_piles[c] = torch.cat(
                        [self.energy_piles[c], class_energies], dim=0
                    )

            else:
                if self.empty_piles:
                    self.sample_fitness_piles[c] = class_fitnesses
                else:
                    self.sample_fitness_piles[c] = torch.cat(
                        [self.sample_fitness_piles[c], class_fitnesses], dim=0
                    )

                fit_samples_indices = torch.argsort(
                    self.sample_fitness_piles[c], dim=0, descending=True
                )[:max_pile_size]

                if self.empty_piles:
                    self.input_sample_piles[c] = class_inputs[fit_samples_indices]
                    self.output_sample_piles[c] = class_outputs[fit_samples_indices]
                    self.energy_piles[c] = class_energies[fit_samples_indices]
                else:
                    self.input_sample_piles[c] = torch.cat(
                        [self.input_sample_piles[c], class_inputs], dim=0
                    )[fit_samples_indices]
                    self.output_sample_piles[c] = torch.cat(
                        [self.output_sample_piles[c], class_outputs], dim=0
                    )[fit_samples_indices]
                    self.energy_piles[c] = torch.cat(
                        [self.energy_piles[c], class_energies], dim=0
                    )[fit_samples_indices]

                self.sample_fitness_piles[c] = self.sample_fitness_piles[c][
                    fit_samples_indices
                ]
        self.empty_piles = False
        if kwargs.get("debug", False):
            print(
                "class pile sizes: ", [len(pile) if pile is not None else None for pile in self.output_sample_piles]
            )


        assert not any(
            [
                len(sample_pile) > max_pile_size if sample_pile is not None else None
                for sample_pile in self.input_sample_piles
            ]
        )

        # Return true if all piles have been filled, else return false
        return all(
            [
                len(sample_pile) >= max_pile_size if sample_pile is not None else None
                for sample_pile in self.input_sample_piles
            ]
        )




def entropy(logits):
    probs = torch.softmax(logits, dim=-1)
    return -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)

class CertaintyBasedCBSelector(ClassBalancedSelector):
    def __init__(
        self,
        class_list: int,
        max_pile_size: int = None,
        mode="min",
    ):
        super(CertaintyBasedCBSelector, self).__init__(
            class_list, max_pile_size
        )
        self.sample_fitness_piles = [None for i in range(self.max_class_index+1)]
        self.mode = mode

    def add(
        self,
        new_inputs: torch.Tensor,
        new_outputs: torch.Tensor,
        new_energies: torch.Tensor,
        **kwargs,
    ):

        max_pile_size = self.max_pile_size
        new_labels = new_outputs.argmax(1)

        if self.mode == "min": # minimizing certainty means maximizing entropy
            new_fitnesses = entropy(new_outputs)
        elif self.mode == "max": # maximizing certainty means minimizing entropy
            new_fitnesses = -entropy(new_outputs)
        else:
            raise f"invalid value for mode: {self.mode}, should be either \"min\" or \"max\""

        for c in self.class_list:
            class_inputs = new_inputs[new_labels == c]
            class_outputs = new_outputs[new_labels == c]
            class_fitnesses = new_fitnesses[new_labels == c]
            class_energies = new_energies[new_labels == c]

            current_pile_size = len(self.sample_fitness_piles[c]) if self.sample_fitness_piles[c] is not None else 0

            if current_pile_size + len(class_fitnesses) < max_pile_size:
                if self.empty_piles:
                    self.input_sample_piles[c] = class_inputs
                    self.output_sample_piles[c] = class_outputs
                    self.sample_fitness_piles[c] = class_fitnesses
                    self.energy_piles[c] = class_energies
                else:
                    self.input_sample_piles[c] = torch.cat(
                        [self.input_sample_piles[c], class_inputs], dim=0
                    )
                    self.output_sample_piles[c] = torch.cat(
                        [self.output_sample_piles[c], class_outputs], dim=0
                    )
                    self.sample_fitness_piles[c] = torch.cat(
                        [self.sample_fitness_piles[c], class_fitnesses], dim=0
                    )
                    self.energy_piles[c] = torch.cat(
                        [self.energy_piles[c], class_energies], dim=0
                    )

            else:
                if self.empty_piles:
                    self.sample_fitness_piles[c] = class_fitnesses
                else:
                    self.sample_fitness_piles[c] = torch.cat(
                        [self.sample_fitness_piles[c], class_fitnesses], dim=0
                    )

                # samples are sorted from highest to lowest fitness, and only the best {max_pile_size} are kept
                fit_samples_indices = torch.argsort(
                    self.sample_fitness_piles[c], dim=0, descending=True
                )[:max_pile_size]

                if self.empty_piles:
                    self.input_sample_piles[c] = class_inputs[fit_samples_indices]
                    self.output_sample_piles[c] = class_outputs[fit_samples_indices]
                    self.energy_piles[c] = class_energies[fit_samples_indices]
                else:
                    self.input_sample_piles[c] = torch.cat(
                        [self.input_sample_piles[c], class_inputs], dim=0
                    )[fit_samples_indices]
                    self.output_sample_piles[c] = torch.cat(
                        [self.output_sample_piles[c], class_outputs], dim=0
                    )[fit_samples_indices]
                    self.energy_piles[c] = torch.cat(
                        [self.energy_piles[c], class_energies], dim=0
                    )[fit_samples_indices]

                self.sample_fitness_piles[c] = self.sample_fitness_piles[c][
                    fit_samples_indices
                ]
        self.empty_piles = False
        if kwargs.get("debug", False):
            print(
                "class pile sizes: ", [len(pile) if pile is not None else None for pile in self.output_sample_piles]
            )


        # Return true if all piles have been filled, else return false
        return all(
            [
                len(sample_pile) == max_pile_size if sample_pile is not None else None
                for sample_pile in self.input_sample_piles
            ]
        )
