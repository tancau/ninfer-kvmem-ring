"""Bonsai 2.5 PQ2_0/PTQ1_0 text, Vision and composite DSpine draft.

The Bonsai ternary recipes prepare the rotated text tower but do not import the
GGUF draft's carried block tensors. Run the shared companion importer afterwards
so the DSpine body keeps its released Q4_K blocks and its context K/V aliases.
Vision keeps the official mixed Q4/Q5/Q6/Q8 representation.
"""
from tools.convert.gguf_blocks import _companions
from tools.convert.ternary import bonsai2_27b_ptq1, bonsai2_27b_ternary


def _combined(text_recipe):
    def configure(model, recipe, sources):
        text_recipe(model, recipe, sources)
        _companions(model, recipe, sources)
    return configure


def configure(model, recipe, sources):
    _combined(bonsai2_27b_ternary)(model, recipe, sources)


def configure_ptq1(model, recipe, sources):
    _combined(bonsai2_27b_ptq1)(model, recipe, sources)
