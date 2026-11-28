"""AutoSelection transfer: recipe catalog, operators, search and exact-K quota."""

from .bridge import AutoSelectionBridge
from .evaluator_bridge import BrokerEvaluator, MockEvaluator
from .quota_adapter import apply_quota
from .recipe import OPERATOR_CATALOG, Recipe, RecipeStep, encode_recipe
from .search import BudgetedRecipeSearch, LocalEditProposer, RandomProposer
from .surrogate import GPRegressor

__all__ = [
    "AutoSelectionBridge",
    "BrokerEvaluator",
    "MockEvaluator",
    "apply_quota",
    "OPERATOR_CATALOG",
    "Recipe",
    "RecipeStep",
    "encode_recipe",
    "BudgetedRecipeSearch",
    "LocalEditProposer",
    "RandomProposer",
    "GPRegressor",
]
