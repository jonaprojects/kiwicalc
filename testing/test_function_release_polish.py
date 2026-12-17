"""Regression tests for 2.0.0 release polish: artist returns, collection/chain serialization, exports."""

import json

import matplotlib.pyplot as plt
import pytest

import kiwicalc as kw
import kiwicalc.functions as kw_functions
from kiwicalc.serialization import dumps, object_from_dict, object_to_dict


def test_function_collection_and_chain_plotting_return_artists_and_forward_axes():
    fig, ax = plt.subplots()
    artist = kw.Function("f(x)=x^2").plot(values=[-1, 0, 1], fig=fig, ax=ax, show=False)
    assert artist is not None
    assert ax.lines

    scatter_artist = kw.Function("f(x)=x").scatter(start=-1, stop=1, step=1, fig=fig, ax=ax, show=False)
    assert scatter_artist is not None

    collection_artists = kw.FunctionCollection("f(x)=x", "g(x)=x^2").plot(
        start=-1, stop=1, step=1, fig=fig, ax=ax, show=False
    )
    assert collection_artists
    assert len(collection_artists) == 2

    chain_artist = kw.FunctionChain("f(x)=x+1", "g(x)=2x").plot(
        values=[0, 1], fig=fig, ax=ax, show=False
    )
    assert chain_artist is not None
    chain_scatter = kw.FunctionChain("f(x)=x+1", "g(x)=2x").scatter(
        values=[0, 1], fig=fig, ax=ax, show=False
    )
    assert chain_scatter is not None
    plt.close(fig)

    fig3d = plt.figure()
    ax3d = fig3d.add_subplot(111, projection="3d")
    surface_artist = kw.Function("f(x,y)=x+y").plot(start=0, stop=1, step=1, fig=fig3d, ax=ax3d, show=False)
    assert surface_artist is not None
    plt.close(fig3d)


def test_function_collection_and_chain_serialization_round_trip():
    collection = kw.FunctionCollection("f(x)=x+1", "g(x)=x^2")
    restored_collection = kw.FunctionCollection.from_json(collection.to_json())
    assert isinstance(restored_collection, kw.FunctionCollection)
    assert restored_collection.functions == collection.functions
    assert restored_collection.values(3) == [4, 9]

    central_collection = object_from_dict(object_to_dict(collection))
    assert isinstance(central_collection, kw.FunctionCollection)
    assert central_collection.functions == collection.functions

    chain = kw.FunctionChain("f(x,y)=x+y", "g(z)=2z", "h(w)=w-1")
    restored_chain = kw.FunctionChain.from_json(chain.to_json())
    assert isinstance(restored_chain, kw.FunctionChain)
    assert restored_chain.functions == chain.functions
    assert restored_chain(2, 3) == 9

    central_chain = object_from_dict(object_to_dict(chain))
    assert isinstance(central_chain, kw.FunctionChain)
    assert central_chain(2, 3) == 9
    assert json.loads(dumps(chain)) == chain.to_dict()

    with pytest.raises(TypeError, match="cannot be serialized"):
        kw.FunctionCollection(lambda x: x + 1).to_dict()
    with pytest.raises(TypeError, match="cannot be serialized"):
        object_to_dict(kw.FunctionChain(lambda x: x + 1))
    with pytest.raises(ValueError):
        kw.FunctionCollection.from_dict({"type": "function_collection"})


def test_package_exports_and_version_metadata():
    assert kw.__version__ == "2.0.0"
    assert "__version__" in kw.__all__
    assert kw_functions.__all__ == ["Function", "FunctionCollection", "FunctionChain"]
