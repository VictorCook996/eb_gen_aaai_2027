#%% Init
from enum import auto, Enum, Flag
from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import Tuple


class ValidatedFlag(Flag):
    @classmethod
    def _get_incompatible_groups(cls):
        """Override this to define mutually exclusive flag groups"""
        return []

    def __or__(self, other):
        result = super().__or__(other)

        self._validate(result)
        return result

    def _validate(self, flags):
        for group in self._get_incompatible_groups():
            active_in_group = [flag for flag in group if flags & flag]
            if len(active_in_group) > 1:
                names = [flag.name for flag in active_in_group]
                raise ValueError(f"Cannot combine flags: {', '.join(names)}")

    @classmethod
    def from_names(cls, names):
        """Return OR-combined flags from an iterable of flag names (or a single name)."""
        if isinstance(names, (str, bytes)):
            return cls[names.upper()]
        if not isinstance(names, (list, tuple, set)):
            raise TypeError("names must be a string or an iterable of strings")
        result = cls(0)
        for n in names:
            result |= cls[n.upper()]
        return result

    def to_names(self):
        """Return a list of the names of the active flags."""
        if self == self.__class__(0):
            return [self.name.lower()]
        return [flag.name.lower() for flag in self if flag != self.__class__(0)]

    def gen_filename_str(self):
        if self == self.__class__(0):
            return "none"
        return "_".join(sorted(flag.name.lower() for flag in self if flag != self.__class__(0)))

    def __repr__(self):
        return self.name


class EnergyElement(ValidatedFlag):
    INPUT = auto()
    REGULARIZATION = auto()
    REG = REGULARIZATION

    CONV = auto()
    DENSE = auto()

    INTERACTION = CONV|DENSE
    INTER = INTERACTION
    COST = auto()
    NONE = auto()



    INCOST = auto()
    OUTCOST = COST

    PARAM = INTER | INPUT # Part of the energy which depends directly on the model parameters

    FREE = INTER | COST | REG
    FULL = INPUT | FREE
    NEWFULL = FULL | INCOST

    NOCOST = INPUT | INTER | REG

    @classmethod
    def _get_incompatible_groups(cls):
        none_incompatibility = [[flag, cls.NONE] for flag in cls if flag != cls.NONE]
        return [
        ] + none_incompatibility

    def __or__(self, other):
        return super().__or__(other)

EnergyElem = EnergyElement

#%% ContinualStrategy
class ContinualStrategy(ValidatedFlag):
    FT = auto()          # Fine-tuning
    EWC = auto()        # Elastic Weight Consolidation
    SI = auto()         # Synaptic Intelligence
    # LWF = auto()        # Learning without Forgetting
    # A_GEM = auto()      # Averaged Gradient Episodic Memory
    ER = auto()         # Experience Replay
    EB_GEN_REPLAY = auto()  # Energy Based Generative Replay
    EB_GEN = EB_GEN_REPLAY

    GEN_REPLAY = auto()  # Generative Replay
    GEN = GEN_REPLAY

    # GDUMB = auto()      # Greedy Sampler with a Unified Memory Buffer
    # DER = auto()        # Dark Experience Replay
    # DGR = auto()        # Deep Generative Replay
    NONE = FT       # No continual learning strategy


    @classmethod
    def _get_incompatible_groups(cls):
        none_incompatibility = [[flag, cls.NONE] for flag in cls if flag != cls.NONE]
        return [
            []
        ] + none_incompatibility

    def __or__(self, other):
        return super().__or__(other)

CLStrat = ContinualStrategy

#%% test continual strategy flags


#%%


class InputWeightType(ValidatedFlag):
    INT = auto()
    EXT = auto()
    SOFT = auto() # in use but not implemented yet
    NONE = auto() # not in use for now
    FULL = auto()
    FIRST = auto()

    @classmethod
    def _get_incompatible_groups(cls):
        return [
            [cls.INT, cls.EXT],
            [cls.INT, cls.SOFT],
            [cls.FULL, cls.FIRST, cls.SOFT]
        ]+[[cls.NONE, flag] for flag in cls if flag != cls.NONE]

    def __or__(self, other):
        return super().__or__(other)


InType = InputWeightType

class OutputWeightType(ValidatedFlag):
    INT = auto()
    EXT = auto()
    NONE = auto() # output with no linear layer
    FULL = auto()
    LAST = auto()
    SOFT = auto()

    @classmethod
    def _get_incompatible_groups(cls):
        return [
            [cls.INT, cls.EXT],
            [cls.INT, cls.SOFT],
            [cls.FULL, cls.LAST, cls.SOFT]
        ]+[[cls.NONE, flag] for flag in cls if flag not in [cls.NONE, cls.INT]]

    def __or__(self, other):
        return super().__or__(other)

OutType = OutputWeightType




# SelfLink and InterLink are used to define the connectivity within and between layers in a neural network.

class SelfLink(ValidatedFlag):
    DENSE = auto()
    SPARSE = auto()
    NONE = auto()
    LOCAL = auto()

    @classmethod
    def _get_incompatible_groups(cls):
        return [
            [cls.DENSE, cls.SPARSE, cls.NONE]
        ]

    def __or__(self, other):
        return super().__or__(other)



@dataclass
@abstractmethod
class SelfLinkCfg(ABC):
    type: SelfLink

@dataclass
class SelfDense(SelfLinkCfg):
    type: SelfLink = SelfLink.DENSE

@dataclass
class SelfSparse(SelfLinkCfg):
    frac: Tuple[float]|float = 0.5
    type: SelfLink = SelfLink.SPARSE

@dataclass
class SelfLocal(SelfLinkCfg):
    kernel_size: Tuple[int,int]|int = 3
    type: SelfLink = SelfLink.LOCAL

@dataclass
class SelfNone(SelfLinkCfg):
    type: SelfLink = SelfLink.NONE


class InterLink(ValidatedFlag):
    DENSE = auto()
    SMALL = auto()
    SPARSE = auto()
    NONE = auto()

    @classmethod
    def _get_incompatible_groups(cls):
        return [
            [cls.DENSE, cls.SMALL, cls.SPARSE, cls.NONE]
        ]

    def __or__(self, other):
        return super().__or__(other)


@dataclass
@abstractmethod
class InterLinkCfg(ABC):
    type: InterLink

@dataclass
class InterDense(InterLinkCfg):
    type: InterLink = InterLink.DENSE

@dataclass
class InterSparse(InterLinkCfg):
    frac: Tuple[float]|float = 0.5
    type: InterLink = InterLink.SPARSE

@dataclass
class InterSmall(InterLinkCfg):
    frac: Tuple[float]|float = 0.5
    type: InterLink = InterLink.SMALL

@dataclass
class InterNone(InterLinkCfg):
    type: InterLink = InterLink.NONE


def get_inter_link(_type:str|list[str]|InterLink)->InterLinkCfg:
    if not isinstance(_type, InterLink):
        _type = InterLink.from_names(_type)

    if InterLink.DENSE in _type:
        return InterDense
    elif InterLink.SPARSE in _type:
        return InterSparse
    elif InterLink.SMALL in _type:
        return InterSmall
    elif InterLink.NONE in _type:
        return InterNone
    else:
        raise ValueError("InterLink type '{}' is not supported".format(_type))


def get_self_link(_type:str|list[str]|SelfLink)->SelfLinkCfg:
    if not isinstance(_type, SelfLink):
        _type = SelfLink.from_names(_type)

    if SelfLink.DENSE in _type:
        return SelfDense
    elif SelfLink.SPARSE in _type:
        return SelfSparse
    elif SelfLink.LOCAL in _type:
        return SelfLocal
    elif SelfLink.NONE in _type:
        return SelfNone
    else:
        raise ValueError("SelfLink type '{}' is not supported".format(_type))
