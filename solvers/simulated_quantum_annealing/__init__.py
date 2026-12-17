"""
General-purpose Zephyr quantum annealer emulator.
"""

from .s1_hardware import (
    Hardware,
    Schedule,
    IsingArrays,
    ProgrammingConfig,
    SystematicICE,
    ProgrammedProblem,
    Programmer,
)

from .s2_embedding import (
    EmbeddedProblem,
    EmbeddingError,
    build_embedding,
    find_embeddings,
    select_best,
)

from .s3_samplers import (
    SAFreezeout,
    SVMCSampler,
    SQASampler,
    make_sampler,
)

from .s4_postprocess import (
    DescentConfig,
    GreedyDescent,
    Postprocessor,
    PostprocessResult,
)

from .emulator import (
    EmulatedQPU,
    EmulationResult,
    ProgrammingCycle,
)