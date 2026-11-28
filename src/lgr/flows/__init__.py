"""Flows subpackage — analytical flow definitions and trajectory integration."""

from lgr.flows.base import FlowBase
from lgr.flows.gyre import DoubleGyre
from lgr.flows.bickley_jet import BickleyJet
from lgr.flows.abc_flow import ABCFlow
from lgr.flows.ocean import GulfStreamJet
from lgr.flows.registry import register_flow, get_flow, registered_flows

__all__ = [
    "FlowBase",
    "DoubleGyre",
    "BickleyJet",
    "ABCFlow",
    "GulfStreamJet",
    "register_flow",
    "get_flow",
    "registered_flows",
]
