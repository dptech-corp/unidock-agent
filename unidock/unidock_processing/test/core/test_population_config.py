"""Exercise population configuration through the Python adapters without a GPU."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from unidock_processing.cli.docking import CLICommand
from unidock_processing.core import engine
from unidock_processing.core.runner import UnidockProtocolRunner
from unidock_processing.io.yaml import UnidockConfig


def _mock_ud2(monkeypatch, features="population_search"):
    calls = []

    def run(args, **kwargs):
        if args[1] == "--version":
            version = f"UD2 C++ Engine Version: 0.4.8\nFeatures: {features}\n"
            return SimpleNamespace(returncode=0, stdout=version, stderr="")
        calls.append(yaml.safe_load(Path(args[1]).read_text()))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(engine, "find_ud2_binary", lambda: "ud2")
    monkeypatch.setattr(engine.subprocess, "run", run)
    return calls


@pytest.mark.parametrize("size, mode, budget", [
    (512, "diverse", None), (1024, "random", 91), (2048, "score", 121), (2048, "diverse", 121),
])
def test_population_from_yaml(tmp_path, monkeypatch, size, mode, budget):
    advanced = {"exhaustiveness": size, "mc_steps": 3, "opt_steps": (budget or 61) - 1,
                "num_pose": 1, "rescore_pool": 10}
    if budget is not None:
        advanced["population_evaluations"] = budget
    path = tmp_path / "job.yaml"
    path.write_text(yaml.safe_dump({
        "Settings": {"search_mode": "free", "population_search": mode, "cnn_rescore": True},
        "Advanced": advanced,
        "Preprocessing": {"temp_dir_name": str(tmp_path)},
    }))
    parser = argparse.ArgumentParser()
    CLICommand.add_arguments(parser)
    calls = _mock_ud2(monkeypatch)
    monkeypatch.setattr(UnidockProtocolRunner, "run_unidock_protocol", UnidockProtocolRunner._run_engine)
    CLICommand.run(parser.parse_args(["-cf", str(path), "-r", "rec.dms", "-l", "lig.sdf"]))
    job, = calls
    assert job["Settings"]["population_search"] == mode
    assert job["Settings"]["search_mode"] == "free"
    for key, value in {**advanced, "population_evaluations": budget or 61, "num_pose": 10,
                       "rmsd_limit": 0.5}.items():
        assert job["Advanced"][key] == value


def _runner(tmp_path, **overrides):
    options = dict(search_mode="free", population_search="diverse", mc_steps=3, opt_steps=60)
    options.update(overrides)
    return UnidockProtocolRunner("rec.dms", ["lig.sdf"], (1, 2, 3), working_dir_name=str(tmp_path), **options)


def test_population_off_and_selected_poses(tmp_path, monkeypatch):
    opts = UnidockConfig.from_dict(yaml.safe_load("Settings: {population_search: off}")).to_protocol_kwargs()
    assert opts["population_search"] == "off"
    calls = _mock_ud2(monkeypatch, features="")
    _runner(tmp_path, population_search=opts["population_search"])._run_engine()
    _runner(tmp_path)._run_engine(selected_poses="poses.sqlite", output_dir=str(tmp_path))
    assert [job["Settings"]["task"] for job in calls] == ["screen", "score"]
    for job in calls:
        assert "population_search" not in job["Settings"]
        assert "population_evaluations" not in job["Advanced"]


def test_population_requires_support(tmp_path, monkeypatch):
    calls = _mock_ud2(monkeypatch, features="other_feature")
    with pytest.raises(RuntimeError, match="population_search"):
        _runner(tmp_path)._run_engine()
    assert not calls
    assert not (tmp_path / "_ud2_engine_config.yaml").exists()
    monkeypatch.setattr(engine, "find_ud2_binary", lambda: None)
    with pytest.raises(RuntimeError, match="pybind11"):
        _runner(tmp_path)._run_engine()


@pytest.mark.parametrize('mode', ['off', 'diverse'])
@pytest.mark.parametrize('selector', [{'donor':'X:12:ARG:NE:HE'}, {'donor':'X:12:ARG:NH1'},
                                      {'acceptor':'X:12:ARG:O'},
                                      {'sites': [{'donor': 'Y:17:ASN:ND2'}, {'acceptor': 'Y:17:ASN:OD1'}],
                                       'aggregation': 'max', 'min_contacts': 2},
                                      {'sites': [{'cation': 'X:12:ARG'}, {'cation': 'B:24:LYS'}]},
                                      {'sites': [{'aromatic': 'A:11:PHE', 'geometry': 'auto'}]}])
def test_template_free_receptor_bias_from_yaml(tmp_path, monkeypatch, mode, selector):
    """The high-level YAML and CLI honor a receptor site plugin without a template or aligner."""
    from pydantic import BaseModel
    from unidock_processing.io import yaml as yaml_mod
    from unidock_processing.plugins.base import Plugin

    class DonorConfig(BaseModel):
        bias_type: str
        donor: str = None
        acceptor: str = None
        sites: list = None
        aggregation: str = None
        min_contacts: int = None

    class DonorPlugin(Plugin):
        name = 'bias'
        config_model = DonorConfig
        flatten_config = False

        @classmethod
        def from_config(cls, block):
            plugin = cls()
            plugin.block = block
            return plugin

        def yaml_block(self):
            return {'bias': {'type': self.block.bias_type, **self.block.model_dump(exclude_none=True, exclude={'bias_type'}),
                             'k': 0.05, 'search': True, 'rescore': True, 'refinement': True,
                             'refinement_bias_k': 0.015, 'ranking': False}}

    first = selector.get('sites', [selector])[0]
    kind = 'receptor_hbond'
    if 'cation' in first:
        kind = 'receptor_cation_pi'
    elif 'aromatic' in first:
        kind = 'receptor_pi_pi'
    mapping = yaml_mod.build_config_mapping([DonorPlugin])
    config = yaml_mod.build_unidock_model(mapping, {}, [DonorPlugin])
    monkeypatch.setattr(yaml_mod, 'UnidockConfig', config)
    path = tmp_path / 'job.yaml'
    path.write_text(yaml.safe_dump({
        'Settings': {'search_mode': 'free', 'population_search': mode},
        'Advanced': {'exhaustiveness': 512, 'mc_steps': 3, 'opt_steps': 60},
        'Preprocessing': {'temp_dir_name': str(tmp_path)},
        'bias': {'bias_type': kind, **selector},
    }))
    parser = argparse.ArgumentParser()
    CLICommand.add_arguments(parser)
    calls = _mock_ud2(monkeypatch, features='receptor_hbond receptor_hbond_auto receptor_hbond_multi receptor_cation_pi '
                                             'receptor_pi_pi population_search bias_stages refinement_bias_k')
    monkeypatch.setattr(UnidockProtocolRunner, 'run_unidock_protocol', UnidockProtocolRunner._run_engine)
    CLICommand.run(parser.parse_args(['-cf', str(path), '-r', 'rec.dms', '-l', 'lig.sdf']))
    job, = calls
    assert job['Settings'].get('population_search', 'off') == mode
    selectors = {k: v for k, v in selector.items() if k != 'min_contacts'}
    assert job['bias'] == {'type': kind, **selectors, 'k': 0.05,
                           'search': True, 'rescore': True, 'refinement': True,
                           'refinement_bias_k': 0.015, 'ranking': False}
    monkeypatch.setattr(DonorPlugin, 'from_config', staticmethod(lambda block: None))
    with pytest.raises(RuntimeError, match=f'declined {kind}'):
        yaml_mod.read_unidock_params_from_yaml(path).to_protocol_kwargs()


@pytest.mark.parametrize("options", [
    {"population_search": "other"}, {"population_evaluations": 1}, {"population_evaluations": 513},
    {"population_evaluations": 2.5}, {"exhaustiveness": 600}, {"task": "mc"}, {"search_mode": "balance"},
    {"randomize": False}, {"use_tor_lib": True}, {"mc_steps": 0}, {"mc_steps": 21}, {"opt_steps": -1},
])
def test_invalid_population(tmp_path, options):
    with pytest.raises(ValueError, match="population_"):
        _runner(tmp_path, **options)


@pytest.mark.parametrize("text", [
    "bias: {}\nbias: {}",
    "bias: {search: true, search: false}",
    "bias: {terms: [{type: a, type: b}]}",
    "bias: {terms: [{sites: [{donor: a, donor: b}]}]}",
    "bias: {sites: [{aromatic: A:11:PHE, geometry: auto, geometry: parallel}]}",
    "defaults: &defaults {ranking: true}\nbias: {<<: *defaults, ranking: false}",
    "Advanced: {bias_k: 1, bias_k: 2}",
])
def test_duplicate_bias_yaml_rejected_before_provider_dispatch(tmp_path, text):
    from unidock_processing.io.yaml import read_unidock_params_from_yaml

    path = tmp_path / "job.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="Duplicate bias key"):
        read_unidock_params_from_yaml(path)


@pytest.mark.parametrize('aromatic', [False, True])
def test_combined_provider_to_population(tmp_path, monkeypatch, aromatic):
    """Exercise the launcher and rendered native guidance with synthetic site labels."""
    from pydantic import BaseModel
    from unidock_processing.io import yaml as yaml_mod
    from unidock_processing.plugins.base import Plugin

    class Guidance(BaseModel):
        terms: list
        ranking: bool

    class Provider(Plugin):
        name = 'bias'
        config_model = Guidance
        flatten_config = False

        @classmethod
        def from_config(cls, block):
            provider = cls()
            provider.block = block
            return provider

        def yaml_block(self):
            return {'bias': self.block.model_dump()}

    def install():
        mapping = yaml_mod.build_config_mapping([Provider])
        config = yaml_mod.build_unidock_model(mapping, {}, [Provider])
        monkeypatch.setattr(yaml_mod, 'UnidockConfig', config)

    install()
    with pytest.raises(RuntimeError, match='does not support receptor_pi_pi'):
        yaml_mod.UnidockConfig.from_dict({'bias': {'bias_type': 'receptor_pi_pi',
                                                   'sites': [{'aromatic': 'A:11:PHE'}]}})
    bias = {'terms': [
        {'type': 'receptor_hbond', 'k': 0.04, 'sites': [{'acceptor': 'A:14:ASN:OD1'}]},
        {'type': 'receptor_cation_pi', 'k': 0.02, 'sites': [{'cation': 'A:10:LYS'}],
         'refinement_bias_k': 0.0},
    ], 'ranking': False}
    if aromatic:
        bias['terms'][1].update(type='receptor_pi_pi', sites=[{'aromatic': 'A:11:PHE', 'geometry': 't_shaped'}])
    path = tmp_path / 'job.yaml'
    path.write_text(yaml.safe_dump({
        'Settings': {'search_mode': 'free', 'population_search': 'diverse'},
        'Advanced': {'exhaustiveness': 512, 'mc_steps': 2, 'opt_steps': 40},
        'Preprocessing': {'temp_dir_name': str(tmp_path)},
        'bias': bias,
    }))
    parser = argparse.ArgumentParser()
    CLICommand.add_arguments(parser)
    features = 'population_search receptor_combined bias_stages refinement_bias_k'
    if aromatic:
        features += ' receptor_pi_pi'
    calls = _mock_ud2(monkeypatch, features)
    monkeypatch.setattr(UnidockProtocolRunner, 'run_unidock_protocol', UnidockProtocolRunner._run_engine)
    CLICommand.run(parser.parse_args(['-cf', str(path), '-r', 'rec.dms', '-l', 'lig.sdf']))
    job, = calls
    assert job['Settings']['population_search'] == 'diverse'
    assert job['bias'] == bias
    for extra in ({'template_sdf': 'ref.sdf'}, {'bias_type': 'align'}, {'bias_k': 0}, {'k': 0}):
        with pytest.raises(ValueError, match='mixed with single bias'):
            yaml_mod.UnidockConfig.from_dict({'bias': {**bias, **extra}})
    with pytest.raises(ValueError, match='Advanced.bias'):
        yaml_mod.UnidockConfig.from_dict({'bias': bias, 'Advanced': {'bias_k': 0}})
    monkeypatch.setattr(Provider, 'from_config', staticmethod(lambda block: None))
    with pytest.raises(RuntimeError, match='declined bias.terms'):
        yaml_mod.read_unidock_params_from_yaml(path).to_protocol_kwargs()
    monkeypatch.setattr(Provider, 'config_model', BaseModel)
    install()
    with pytest.raises(RuntimeError, match='does not support bias.terms'):
        yaml_mod.read_unidock_params_from_yaml(path)
