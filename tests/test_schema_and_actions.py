import pytest
from pydantic import ValidationError

from src.data.actions import get_actions
from src.data.schema import Action, Application


def test_action_catalog_size_and_balance():
    actions = get_actions()
    assert 40 <= len(actions) <= 60
    apps = {a.application for a in actions}
    assert apps == {Application.EMAIL, Application.CALENDAR, Application.NOTION}


def test_action_ids_are_unique():
    actions = get_actions()
    ids = [a.action_id for a in actions]
    assert len(ids) == len(set(ids))


def test_action_rejects_invalid_feature_level():
    with pytest.raises(ValidationError):
        Action(
            action_id="x", application=Application.EMAIL, action_type="t",
            description="d", reversibility=3, third_party_visibility=0, stakes=0, ambiguity=0,
        )


def test_feature_vector_order():
    a = Action(
        action_id="x", application=Application.EMAIL, action_type="t", description="d",
        reversibility=2, third_party_visibility=1, stakes=0, ambiguity=1,
    )
    assert a.feature_vector() == [2, 1, 0, 1]
