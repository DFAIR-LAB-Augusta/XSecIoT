import pytest

from firce.utils.arg_parser import parse_sim_args


@pytest.mark.parametrize(
    ('old', 'alias', 'value', 'dest', 'expected'),
    [
        ('--chunk_size', '--chunkSize', '250', 'chunk_size', 250),
        ('--max_rows', '--maxRows', '500', 'max_rows', 500),
    ],
)
def test_alias_matches_old_spelling(old, alias, value, dest, expected):
    base = ['agg.csv', 'flows.csv']
    assert getattr(parse_sim_args([*base, old, value]), dest) == expected
    assert getattr(parse_sim_args([*base, alias, value]), dest) == expected


def test_use_pca_alias_matches_old_spelling():
    base = ['agg.csv', 'flows.csv']
    assert parse_sim_args([*base, '--use-pca']).use_pca is True
    assert parse_sim_args([*base, '--usePCA']).use_pca is True
    assert parse_sim_args(base).use_pca is False
