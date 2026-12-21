from dataclasses import replace

import pytest

from simulator.send_components import Parts, fit, inputs
from simulator.send_value import Point


def test_only_visible_tokens_and_conditional_structure():
    def w(k):
        return (k,)+(0.,)*24
    model = Parts(3,50.,True,w(.4),w(.25),w(12.),w(.1),w(10.))
    # Progress-conditioned saving; rejection can still change next KV catchup.
    assert model.predict(3,0,1,128,[(15,.9)]) == pytest.approx((.4,.1,-.14))
    assert model.act(128,[(1,.7)],[(15,.9)],.6)==(3,0,1)
    assert replace(model,cost_scale=.8).act(128,[(1,.7)],[(15,.9)]*10,.6)==(3,0,10)
    assert model.act(2,[(1,.7)],[(15,.9)],.6)==(1,0,1)
    assert inputs(3,0,1,128,[(15,.9)],True)==inputs(3,0,1,128,[(15,.9),(25,.4)],True)
    for a,b,expected in [(-.1,2.,(0,0)),(1.3,1.1,(1,1)),(.2,-.1,(.2,0))]:
        assert replace(model,progress=w(a),fewer=w(b)).predict(3,0,1,128,[(5,.99)])[:2]==expected


def test_conditional_recomposition_on_identical_information():
    # Across four identical visible prefixes, each conditional head has an exact
    # constant fit, so the recomposed gain must equal the sample average.
    rows = [(Point(0,1,0,1,'stop',e,8.,f,r),[(220,.85)])
            for e,f,r in [(1,66.,1),(1,12.,0),(0,.3,0),(0,0.,0)]]
    for lexical in (False,True):
        model = fit(rows,1,50.,lexical)
        assert model.predict(1,0,1,128,[(220,.85)])==pytest.approx((.5,.25,sum(x.gain for x,_ in rows)/4))
    with pytest.raises(ValueError):
        fit([(replace(rows[0][0],extra=0),rows[0][1])]+rows,1,50.,False)
    with pytest.raises(ValueError):
        replace(model,cost_scale=0.)
