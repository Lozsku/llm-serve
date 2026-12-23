"""Writes the Grafana dashboard (chart/files/dashboard.json): python3 deploy/dashboard.py, then deploy/up.sh"""
import json
import os

YELLOW, RED, GREEN, BLUE = '#ffe600', '#ff1744', '#00e676', '#40c4ff'
TROUBLES = ['Server down', 'Model stuck', 'Too many people', 'Broken answers']


def panel(title, x, y, w, h, queries, kind='timeseries', unit='short', colors={}, options={}, defaults={}, custom={}):
    return {'title': title, 'type': kind, 'gridPos': {'x': x, 'y': y, 'w': w, 'h': h}, 'options': options,
            'datasource': {'type': 'prometheus', 'uid': 'prometheus'},
            'targets': [{'refId': chr(65 + i), 'expr': q, 'legendFormat': name} for i, (name, q) in enumerate(queries)],
            'fieldConfig': {'defaults': {'unit': unit, 'custom': custom, **defaults}, 'overrides': [
                {'matcher': {'id': 'byName', 'options': name}, 'properties': [{'id': 'color', 'value': {'mode': 'fixed', 'fixedColor': c}}]}
                for name, c in colors.items()]}}


def lines(*args, **kw):
    return panel(*args, custom={'lineWidth': 3, 'fillOpacity': 12, 'showPoints': 'never'}, defaults={'min': 0},
                 options={'legend': {'displayMode': 'list', 'placement': 'bottom'}, 'tooltip': {'mode': 'multi'}}, **kw)


def rate(name, seconds=10):
    return f'sum(rate(llm_{name}[{seconds}s]))'


panels = [
    panel('What is wrong?', 0, 0, 24, 8, [(t, f'max(ALERTS{{alertname="{t}", alertstate="firing"}}) or vector(0)') for t in TROUBLES],
          kind='state-timeline', custom={'fillOpacity': 100, 'lineWidth': 0},
          options={'showValue': 'never', 'mergeValues': True, 'rowHeight': 0.8, 'legend': {'showLegend': False}},
          defaults={'color': {'mode': 'thresholds'}, 'thresholds': {'mode': 'absolute', 'steps': [
              {'color': GREEN, 'value': None}, {'color': RED, 'value': 1}]}}),
    lines('Requests per second', 0, 8, 12, 8, [('answered', rate('requests_total{result=~"stop|length"}')),
          ('told to try again', rate('requests_total{result="refused"}')), ('gave up', rate('requests_total{result="gone"}'))],
          colors={'answered': GREEN, 'told to try again': RED, 'gave up': '#ff9100'}),
    lines('Wait for the first words', 12, 8, 12, 8, [(f'{name}', f'histogram_quantile({q}, sum by (le) (rate(llm_first_token_seconds_bucket[10s])))')
          for name, q in (('typical', 0.5), ('slowest 5%', 0.95))], unit='s', colors={'typical': YELLOW, 'slowest 5%': RED}),
    lines('People', 0, 16, 12, 8, [('being answered', 'sum(llm_people_seated)'), ('waiting in line', 'sum(llm_people_waiting)')],
          colors={'being answered': YELLOW, 'waiting in line': RED}),
    lines('Tokens per second', 12, 16, 12, 8, [('written', rate('output_tokens_total', 5))], colors={'written': YELLOW}),
]
for i, p in enumerate(panels):
    p['id'] = i + 1
dashboard = {'title': 'llm-serve', 'uid': 'llm-serve', 'refresh': '1s', 'time': {'from': 'now-3m', 'to': 'now'}, 'timezone': 'browser',
             'schemaVersion': 41, 'panels': panels}
json.dump(dashboard, open(os.path.join(os.path.dirname(__file__), 'chart/files/dashboard.json'), 'w'), indent=1)
