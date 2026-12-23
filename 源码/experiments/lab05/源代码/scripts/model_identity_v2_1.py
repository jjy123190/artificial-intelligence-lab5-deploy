# Conservative versioned identity audit: ignore only unique scalar line order.
import copy
import re
import urllib.parse
from common import digest, file_hash, read_json
from run_output_contract_v1 import exclusive_json, now

POLICY = 'ollama_unique_scalar_parameter_line_order_v1'
PARAMETER_NAMES = {'temperature', 'top_k', 'top_p'}


def normalized_show(show):
    if not isinstance(show, dict) or not isinstance(show.get('parameters'), str):
        raise ValueError('Missing scalar parameter metadata')
    lines = show['parameters'].split('\n')
    if len(lines) != 3:
        raise ValueError('Only the three frozen scalar parameter lines may be reordered')
    names = []
    for line in lines:
        match = re.fullmatch(r'(temperature|top_k|top_p)[ \t]+[0-9]+(?:\.[0-9]+)?', line)
        if not match:
            raise ValueError('Unknown, multiline or non-scalar parameter metadata')
        names.append(match.group(1))
    if set(names) != PARAMETER_NAMES or len(set(names)) != len(names):
        raise ValueError('Duplicate or missing scalar parameter name')
    result = copy.deepcopy(show)
    # Preserve every byte of each line, including value spelling and whitespace.
    # Never sort repeated parameter values, arbitrary lists, templates or other fields.
    result['parameters'] = '\n'.join(sorted(lines))
    return result


def raw_fingerprint(server):
    value = {'server_version':server['version']['version'],
             'model_digest':server['selected_model']['digest'].removeprefix('sha256:'),
             'show_metadata_sha256':digest(server['show'])}
    if 'fingerprint' in server and server['fingerprint'] != value:
        raise ValueError('Raw snapshot fingerprint disagrees with its metadata')
    return value


def stable_fingerprint(server):
    raw = raw_fingerprint(server)
    return {'identity_policy':POLICY, 'server_version':raw['server_version'],
            'model_digest':raw['model_digest'],
            'show_stable_sha256':digest(normalized_show(server['show']))}


def audit_identity(server, reference, expected):
    result = {'identity_policy':POLICY, 'accepted':False,
              'allowed_difference':'Permutation of exactly three unique scalar parameter lines only',
              'raw_metadata_preserved':True}
    try:
        frozen_raw, live_raw = raw_fingerprint(reference), raw_fingerprint(server)
        reference_stable, live_stable = stable_fingerprint(reference), stable_fingerprint(server)
        result.update({'reference_raw_fingerprint':frozen_raw, 'live_raw_fingerprint':live_raw,
            'reference_stable_fingerprint':reference_stable, 'live_stable_fingerprint':live_stable,
            'raw_fingerprints_equal':frozen_raw == live_raw,
            'parameter_line_order_changed':reference['show']['parameters'] != server['show']['parameters']})
        if reference_stable != expected:
            raise ValueError('Planned stable identity does not match the frozen reference')
        if live_stable != expected:
            raise ValueError('Model/version/parameter values or other metadata changed; not a line-order-only difference')
        result['accepted'] = True
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        result['error'] = str(exc)
    return result


def fetch_and_journal(session, base, config, reference, expected, target):
    # Read metadata once and preserve success or rejection; never load/generate.
    snapshot = {'at':now(), 'status':'collecting', 'identity_policy':POLICY,
                'model':config['model'], 'generation_calls':0, 'metadata_responses':{}}
    failure = None
    try:
        parsed = urllib.parse.urlparse(base)
        if parsed.hostname not in {'localhost','127.0.0.1','::1'} or parsed.scheme != 'http':
            raise ValueError('Only the frozen local HTTP Ollama endpoint is permitted')
        responses = snapshot['metadata_responses']
        for name, endpoint in [('version','/api/version'),('tags','/api/tags'),('ps_before','/api/ps'),('show','/api/show')]:
            response = (session.post(base + endpoint, json={'model':config['model']}, timeout=10, allow_redirects=False)
                        if name == 'show' else session.get(base + endpoint, timeout=5, allow_redirects=False))
            try:
                if not 200 <= response.status_code < 300:
                    responses[name] = {'http_status':response.status_code, 'body':response.text}
                    raise ValueError('Metadata HTTP error/redirect: ' + endpoint + ' ' + str(response.status_code))
                responses[name] = response.json()
            finally:
                response.close()
        selected = [model for model in responses['tags'].get('models', [])
                    if model.get('name') == config['model'] or model.get('model') == config['model']]
        if len(selected) != 1:
            raise ValueError('Expected one uniquely installed frozen model')
        server = {'at':snapshot['at'], 'version':responses['version'], 'selected_model':selected[0],
                  'show':responses['show'], 'ps_before':responses['ps_before']}
        server['fingerprint'] = raw_fingerprint(server)
        snapshot['raw_preflight'] = server
        audit = audit_identity(server, reference, expected)
        snapshot['identity_validation'] = audit
        if not audit['accepted']:
            raise ValueError(audit.get('error', 'Identity rejected'))
        snapshot['status'] = 'accepted'
    except Exception as exc:
        failure = exc
        snapshot.update({'status':'rejected', 'error':str(exc), 'error_type':type(exc).__name__})
    # Write before returning or raising, including partial HTTP/metadata failures.
    exclusive_json(target, snapshot)
    if failure is not None:
        raise ValueError(str(failure) + '; preflight evidence retained') from failure
    return snapshot
