"""Tests for the live CSV batch listener: body cap and happy path."""

import http.client

import pytest

from firce.utils.listener import MAX_CONTENT_LENGTH, StreamingBatchServer


@pytest.fixture
def server():
    srv = StreamingBatchServer(host='127.0.0.1', port=0)
    srv.start()
    srv.port = srv._server.server_address[1]
    yield srv
    srv.stop()


def _post(server, body, headers=None):
    conn = http.client.HTTPConnection('127.0.0.1', server.port, timeout=5)
    conn.putrequest('POST', '/')
    for key, value in (headers or {'Content-Length': str(len(body))}).items():
        conn.putheader(key, value)
    conn.endheaders(body)
    response = conn.getresponse()
    status = response.status
    conn.close()
    return status


def test_small_csv_is_queued(server):
    assert _post(server, b'a,b\n1,2\n3,4\n') == 200
    frame = server.queue.get_nowait()
    assert list(frame.columns) == ['a', 'b']
    assert len(frame) == 2


def test_oversized_content_length_gets_413_and_queues_nothing(server):
    assert _post(server, b'a\n1\n', {'Content-Length': str(MAX_CONTENT_LENGTH + 1)}) == 413
    assert server.queue.empty()


@pytest.mark.parametrize('length', ['-5', 'abc'])
def test_bad_content_length_gets_400(server, length):
    assert _post(server, b'a\n1\n', {'Content-Length': length}) == 400
    assert server.queue.empty()
