import pytest

from yeesearch import grammar


@pytest.fixture
def whole_grammar():
    """The whole grammar again after a test that restricts it to a vocabulary."""
    rules, depths, limits = dict(grammar.RULES), dict(grammar.MIN_DEPTH), (grammar.MAX_NESTING, grammar.CHAINS)
    yield
    grammar.RULES.clear()
    grammar.RULES.update(rules)
    grammar.MIN_DEPTH.clear()
    grammar.MIN_DEPTH.update(depths)
    grammar.MAX_NESTING, grammar.CHAINS = limits
