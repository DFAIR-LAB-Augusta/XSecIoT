"""Tests for the RG3 session manifest and VLAN 30 device list."""

import pytest

from firce.experiments.rg3_manifest import (
    DeviceMap,
    ManifestError,
    RG3Manifest,
    load_device_map,
    load_manifest,
)

HEADER = 'schema = 1\ndata_root = "datasets/RG3"\n'


def _session(tag='a', split='train', passive='p-a', review='r-a', extra=''):
    review_line = f'review = "{review}"\n' if review else ''
    return f'[[session]]\ntag = "{tag}"\nsplit = "{split}"\npassive = "{passive}"\n{review_line}{extra}\n'


def _write(tmp_path, body, name='sessions.toml'):
    path = tmp_path / name
    path.write_text(body)
    return path


def test_real_manifest_assignments():
    manifest = load_manifest()
    assert isinstance(manifest, RG3Manifest)
    assert manifest.data_root.name == 'RG3'
    by_tag = {s.tag: s for s in manifest.sessions}
    assert list(by_tag) == ['known-train-03', 'known-train-04', 'known-train-05', 'heldout-eval-01', 'known-eval-01']
    assert [s.tag for s in manifest.sessions_in('train')] == ['known-train-03', 'known-train-04']
    assert [s.tag for s in manifest.sessions_in('calibration')] == ['known-train-05']
    assert [s.tag for s in manifest.sessions_in('heldout_eval')] == ['heldout-eval-01']
    assert [s.tag for s in manifest.sessions_in('pending')] == ['known-eval-01']
    assert manifest.sessions_in('known_eval') == ()
    assert manifest.provisional_tags == ('known-train-05',)
    assert by_tag['known-train-03'].passive == '20261204T213023Z-baseline-LRW63xbJ'
    assert by_tag['known-train-03'].review == '20261205T174840Z-known-train-03-r2'
    assert by_tag['known-train-04'].passive == '20261205T180705Z-extended-1CUeu1PP'
    assert by_tag['known-train-04'].review == '20261206T205103Z-known-train-04'
    assert by_tag['known-train-05'].passive == '20261206T205526Z-extended-fhfZ3Ig0'
    assert by_tag['known-train-05'].review == '20261208T191841Z-known-train-05'
    assert by_tag['heldout-eval-01'].passive == '20261208T192429Z-extended-46J7X6De'
    assert by_tag['heldout-eval-01'].review == '20261210T150944Z-heldout-eval-01'
    assert by_tag['known-eval-01'].passive == '20261210T151856Z-extended-VSTyO1QT'
    assert by_tag['known-eval-01'].review is None


def test_only_listed_sessions_are_loaded(tmp_path):
    manifest = load_manifest(_write(tmp_path, HEADER + _session()))
    assert [s.tag for s in manifest.sessions] == ['a']


def test_provisional_flag_and_default(tmp_path):
    body = HEADER + _session(extra='provisional = true') + _session('b', passive='p-b')
    manifest = load_manifest(_write(tmp_path, body))
    assert [s.provisional for s in manifest.sessions] == [True, False]


def test_non_bool_provisional_rejected(tmp_path):
    with pytest.raises(ManifestError, match='provisional must be a bool'):
        load_manifest(_write(tmp_path, HEADER + _session(extra='provisional = "yes"')))


def test_pending_without_known_eval_is_allowed(tmp_path):
    body = HEADER + _session() + _session('b', split='pending', passive='p-b', review=None)
    manifest = load_manifest(_write(tmp_path, body))
    assert manifest.sessions_in('known_eval') == ()
    assert [s.tag for s in manifest.sessions_in('pending')] == ['b']


@pytest.mark.parametrize(
    ('tag', 'passive', 'pattern'),
    [('a', 'p-a', 'a'), ('b', 'p-b', 'p-b'), ('x-smoke-1', 'p-x', '*-smoke-*'), ('c', 'p-smoke-c', '*-smoke-*')],
)
def test_excluded_entries_are_rejected(tmp_path, tag, passive, pattern):
    body = HEADER + _session(tag=tag, passive=passive) + f'[excluded]\nnames = ["{pattern}"]\n'
    with pytest.raises(ManifestError, match='excluded'):
        load_manifest(_write(tmp_path, body))


def test_duplicate_tag_rejected(tmp_path):
    body = HEADER + _session() + _session(passive='p-b')
    with pytest.raises(ManifestError, match='tag listed twice'):
        load_manifest(_write(tmp_path, body))


def test_duplicate_passive_rejected(tmp_path):
    body = HEADER + _session() + _session('b')
    with pytest.raises(ManifestError, match='passive folder'):
        load_manifest(_write(tmp_path, body))


def test_unknown_split_rejected(tmp_path):
    with pytest.raises(ManifestError, match='unknown split'):
        load_manifest(_write(tmp_path, HEADER + _session(split='validation')))


def test_missing_review_rejected_unless_pending(tmp_path):
    with pytest.raises(ManifestError, match='requires a review'):
        load_manifest(_write(tmp_path, HEADER + _session(review=None)))


def test_manifest_error_is_value_error():
    assert issubclass(ManifestError, ValueError)


def test_bad_schema_rejected(tmp_path):
    with pytest.raises(ManifestError, match='schema'):
        load_manifest(_write(tmp_path, 'schema = 2\ndata_root = "x"\n'))


CAPEX = {
    '192.168.30.110': 'nestCam',
    '192.168.30.117': 'galaxyA71',
    '192.168.30.142': 'amazonAlexa',
    '192.168.30.151': 'RingDoorbell',
    '192.168.30.153': 'phillipsHub',
    '192.168.30.181': 'roborockVacc',
    '192.168.30.188': 'okpVacc',
    '192.168.30.199': 'niteBirdBulb2',
    '192.168.30.203': 'googleNestMini',
    '192.168.30.214': 'niteBirdBulb1',
    '192.168.30.216': 'kasaSmartPlug',
    '192.168.30.220': 'longPlus-Cam',
}
INFRA = {
    '192.168.30.1': 'gateway',
    '192.168.30.2': 'iot-ap',
    '192.168.30.255': 'broadcast',
    '192.168.30.250': 'decoy',
}
HP_LAP = '192.168.30.139'


def test_device_table():
    dmap = load_device_map()
    assert isinstance(dmap, DeviceMap)
    assert dmap.devices == CAPEX
    assert dmap.infrastructure == INFRA
    assert dmap.attacker_ips == frozenset({HP_LAP})
    assert dmap.fallback == 'other'


@pytest.mark.parametrize(('ip', 'name'), list(CAPEX.items()))
def test_device_endpoint_either_side(ip, name):
    dmap = load_device_map()
    assert dmap.device_for(ip, '8.8.8.8') == name
    assert dmap.device_for('8.8.8.8', ip) == name
    assert dmap.device_for(HP_LAP, ip) == name


@pytest.mark.parametrize(('ip', 'name'), list(INFRA.items()))
def test_infrastructure_ids(ip, name):
    dmap = load_device_map()
    assert dmap.device_for('8.8.8.8', ip) == name
    assert dmap.device_for(ip, HP_LAP) == name


def test_device_wins_over_infrastructure():
    assert load_device_map().device_for('192.168.30.1', '192.168.30.110') == 'nestCam'


def test_unlisted_and_attacker_to_external_is_other():
    dmap = load_device_map()
    assert dmap.device_for(HP_LAP, '8.8.8.8') == 'other'
    assert dmap.device_for('8.8.8.8', HP_LAP) == 'other'
    assert dmap.device_for('192.168.30.77', '10.0.0.1') == 'other'


def test_device_map_rejects_attacker_overlap(tmp_path):
    body = 'schema = 1\n[attacker]\nips = ["1.1.1.1"]\n[[device]]\ncapex = "x"\nip = "1.1.1.1"\n'
    with pytest.raises(ManifestError, match='attacker'):
        load_device_map(_write(tmp_path, body, 'd.toml'))
