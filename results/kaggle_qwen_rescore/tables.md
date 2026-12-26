
## rich: training seeds [0, 1, 2]

### stream, N=1000

| method | one_shot_new | all | all_new | new_rel_new | new_value_new | oldest_quarter_new | general_same_answer | write ms |
|---|---|---|---|---|---|---|---|---|
| hebbian | 8.6 ±18.6 | 1.7 ±6.6 | 1.5 ±5.9 | 1.9 ±7.0 | 0.0 ±0.0 | 1.9 ±7.9 | 5.6 ±9.6 | 0.07 |
| delta | 34.1 ±10.7 | 22.7 ±35.4 | 12.7 ±18.4 | 13.0 ±16.8 | 0.1 ±0.4 | 9.1 ±10.6 | 19.6 ±8.0 | 0.17 |
| titans_style | 21.1 ±8.6 | 21.7 ±32.6 | 12.4 ±14.7 | 12.1 ±11.3 | 0.0 ±0.0 | 8.3 ±5.7 | 28.9 ±10.0 | 0.17 |
| kalman_reopen | 20.0 ±28.5 | 27.2 ±44.3 | 13.3 ±19.9 | 11.2 ±15.8 | 0.3 ±0.7 | 14.3 ±22.2 | 14.1 ±20.0 | 2.42 |
| provenance | 20.0 ±28.5 | 27.2 ±44.3 | 13.3 ±19.9 | 11.2 ±15.8 | 0.3 ±0.7 | 14.3 ±22.2 | 14.1 ±20.0 | 2.57 |
| provenance_direct | 31.1 ±10.1 | 23.6 ±38.3 | 12.8 ±20.7 | 11.9 ±15.8 | 0.1 ±0.4 | 11.2 ±16.6 | 22.6 ±15.2 | 1.79 |
| slots | 28.8 ±5.9 | 30.7 ±55.4 | 17.1 ±28.5 | 15.5 ±25.2 | 0.0 ±0.0 | 16.5 ±28.8 | 52.2 ±12.6 | 0.36 |
| slots_soft | 28.1 ±9.9 | 30.7 ±55.6 | 16.9 ±30.1 | 15.1 ±26.7 | 0.1 ±0.4 | 16.1 ±30.6 | 52.2 ±12.6 | 0.35 |
| wide_matched | 37.8 ±18.7 | 28.7 ±50.1 | 18.3 ±34.0 | 17.0 ±27.0 | 0.0 ±0.0 | 13.7 ±25.2 | 36.3 ±16.9 | 1.75 |
| frozen | - | - | 2.1 ±0.0 | - | - | - | - | - |
| rag_top4 | - | - | 30.6 ±53.0 | - | - | - | - | - |
| rag_top1 | - | - | 35.8 ±69.3 | - | - | - | - | - |
| given_exact_statement | - | - | 77.4 ±0.0 | - | - | - | - | - |
| icl_last20 | - | - | 3.7 ±0.0 | - | - | - | - | - |

### trust accuracy

| method | honest | minority | colluding | majority |
|---|---|---|---|---|
| delta | 27.6 ±46.0 | 20.5 ±27.2 | 20.4 ±30.6 | 14.3 ±18.2 |
| kalman | 25.8 ±41.2 | 16.7 ±20.6 | 14.9 ±23.1 | 9.4 ±9.2 |
| kalman_reopen | 25.3 ±41.3 | 12.9 ±16.3 | 12.4 ±20.2 | 7.4 ±6.8 |
| provenance | 25.5 ±39.9 | 22.1 ±34.4 | 20.0 ±31.6 | 14.9 ±20.7 |
| provenance_direct | 27.7 ±44.0 | 25.4 ±41.7 | 24.9 ±43.0 | 22.2 ±29.3 |
| oracle | 25.3 ±41.3 | 22.1 ±35.0 | 19.9 ±32.3 | 16.9 ±19.9 |
| table | 24.4 ±38.6 | 23.3 ±38.3 | 22.6 ±38.5 | 19.9 ±31.1 |
| table_soft | 24.1 ±41.1 | 23.2 ±40.6 | 22.5 ±40.3 | 19.6 ±33.7 |

### trust ranking (AUC)

| method | honest | minority | colluding | majority |
|---|---|---|---|---|
| provenance | - | 93.3 ±28.7 | 95.6 ±19.1 | 91.9 ±35.1 |
| provenance_direct | - | 94.8 ±22.3 | 91.9 ±35.1 | 89.6 ±44.6 |
| oracle | - | 100.0 ±0.0 | 100.0 ±0.0 | 100.0 ±0.0 |
| table | - | 91.9 ±35.1 | 95.6 ±19.1 | 85.2 ±63.7 |
| table_soft | - | 91.9 ±35.1 | 95.6 ±19.1 | 85.2 ±63.7 |

strength test:
  {'exp': 'strength', 'rule': 'direct_read', 'seed': 0, 'ss': 0, 'N': 1000, 'real': 0.649, 'shuffled': 0.652, 'full': 0.669, 'strength_mean': 0.6961638331413269, 'cond': 'rich'}
  {'exp': 'strength', 'rule': 'direct_read', 'seed': 0, 'ss': 1, 'N': 1000, 'real': 0.621, 'shuffled': 0.629, 'full': 0.641, 'strength_mean': 0.6976389288902283, 'cond': 'rich'}
  {'exp': 'strength', 'rule': 'direct_read', 'seed': 0, 'ss': 2, 'N': 1000, 'real': 0.629, 'shuffled': 0.644, 'full': 0.655, 'strength_mean': 0.7012968063354492, 'cond': 'rich'}
  {'exp': 'strength', 'rule': 'direct_read', 'seed': 1, 'ss': 0, 'N': 1000, 'real': 0.638, 'shuffled': 0.638, 'full': 0.676, 'strength_mean': 0.7405732870101929, 'cond': 'rich'}
  {'exp': 'strength', 'rule': 'direct_read', 'seed': 1, 'ss': 1, 'N': 1000, 'real': 0.605, 'shuffled': 0.611, 'full': 0.645, 'strength_mean': 0.7431656718254089, 'cond': 'rich'}
  {'exp': 'strength', 'rule': 'direct_read', 'seed': 1, 'ss': 2, 'N': 1000, 'real': 0.619, 'shuffled': 0.624, 'full': 0.655, 'strength_mean': 0.7533650398254395, 'cond': 'rich'}

## narrow: training seeds [0, 1, 2]

### stream, N=1000

| method | one_shot_new | all | all_new | new_rel_new | new_value_new | oldest_quarter_new | general_same_answer | write ms |
|---|---|---|---|---|---|---|---|---|
| hebbian | 12.9 ±3.0 | 5.9 ±4.6 | 4.5 ±3.0 | 5.4 ±3.4 | 0.3 ±0.7 | 4.7 ±3.7 | 12.2 ±9.6 | 0.08 |
| delta | 22.2 ±3.6 | 37.5 ±1.6 | 12.8 ±1.2 | 16.4 ±1.5 | 1.4 ±2.8 | 9.9 ±3.7 | 21.9 ±13.6 | 0.17 |
| titans_style | 11.8 ±2.6 | 35.3 ±2.7 | 10.6 ±0.9 | 14.6 ±2.1 | 1.8 ±4.5 | 6.7 ±2.6 | 30.7 ±8.4 | 0.17 |
| kalman_reopen | 14.8 ±4.0 | 37.5 ±3.6 | 9.7 ±3.1 | 13.5 ±1.2 | 1.4 ±1.8 | 9.7 ±2.3 | 18.1 ±8.9 | 2.41 |
| provenance | 14.8 ±4.0 | 37.5 ±3.6 | 9.7 ±3.1 | 13.5 ±1.2 | 1.4 ±1.8 | 9.7 ±2.3 | 18.1 ±8.9 | 2.57 |
| provenance_direct | 18.8 ±4.3 | 39.9 ±3.3 | 11.8 ±1.7 | 16.3 ±4.3 | 1.4 ±2.4 | 10.8 ±0.9 | 21.1 ±2.8 | 1.81 |
| slots | 11.9 ±8.3 | 51.6 ±2.0 | 11.0 ±7.4 | 16.3 ±7.4 | 1.6 ±3.5 | 11.7 ±4.2 | 61.1 ±29.1 | 0.37 |
| slots_soft | 11.8 ±9.0 | 51.3 ±0.8 | 10.9 ±7.9 | 16.2 ±7.9 | 1.3 ±4.4 | 11.5 ±5.4 | 61.1 ±29.1 | 0.37 |
| wide_matched | 29.1 ±0.7 | 48.7 ±4.6 | 22.0 ±2.6 | 25.3 ±6.9 | 2.4 ±6.0 | 19.4 ±7.8 | 34.1 ±8.4 | 1.75 |
| frozen | - | - | 2.0 ±0.0 | - | - | - | - | - |
| rag_top4 | - | - | 50.7 ±1.3 | - | - | - | - | - |
| rag_top1 | - | - | 55.1 ±3.0 | - | - | - | - | - |
| given_exact_statement | - | - | 77.4 ±0.0 | - | - | - | - | - |
| icl_last20 | - | - | 4.2 ±0.0 | - | - | - | - | - |

### trust accuracy

| method | honest | minority | colluding | majority |
|---|---|---|---|---|
| delta | 27.4 ±4.3 | 17.4 ±1.0 | 17.6 ±2.8 | 13.3 ±1.3 |
| kalman | 22.2 ±1.7 | 10.3 ±3.1 | 10.4 ±1.3 | 7.3 ±2.2 |
| kalman_reopen | 19.6 ±2.3 | 6.3 ±2.3 | 7.0 ±2.9 | 5.0 ±1.7 |
| provenance | 19.6 ±2.3 | 14.5 ±3.9 | 13.2 ±2.7 | 10.2 ±4.2 |
| provenance_direct | 25.5 ±2.5 | 21.7 ±1.7 | 21.5 ±1.9 | 18.6 ±1.2 |
| oracle | 19.6 ±2.3 | 14.4 ±4.2 | 13.7 ±1.5 | 10.8 ±5.8 |
| table | 13.9 ±6.6 | 13.2 ±8.3 | 13.3 ±7.5 | 11.9 ±7.4 |
| table_soft | 14.0 ±7.9 | 13.3 ±9.3 | 13.7 ±9.0 | 12.0 ±8.2 |

### trust ranking (AUC)

| method | honest | minority | colluding | majority |
|---|---|---|---|---|
| provenance | - | 100.0 ±0.0 | 100.0 ±0.0 | 100.0 ±0.0 |
| provenance_direct | - | 100.0 ±0.0 | 100.0 ±0.0 | 100.0 ±0.0 |
| oracle | - | 100.0 ±0.0 | 100.0 ±0.0 | 100.0 ±0.0 |
| table | - | 100.0 ±0.0 | 100.0 ±0.0 | 100.0 ±0.0 |
| table_soft | - | 100.0 ±0.0 | 100.0 ±0.0 | 100.0 ±0.0 |

strength test:
  {'exp': 'strength', 'rule': 'direct_read', 'seed': 0, 'ss': 0, 'N': 1000, 'real': 0.638, 'shuffled': 0.656, 'full': 0.671, 'strength_mean': 0.6521948575973511, 'cond': 'narrow'}
  {'exp': 'strength', 'rule': 'direct_read', 'seed': 0, 'ss': 1, 'N': 1000, 'real': 0.637, 'shuffled': 0.635, 'full': 0.665, 'strength_mean': 0.6521872282028198, 'cond': 'narrow'}
  {'exp': 'strength', 'rule': 'direct_read', 'seed': 0, 'ss': 2, 'N': 1000, 'real': 0.628, 'shuffled': 0.638, 'full': 0.668, 'strength_mean': 0.6497122645378113, 'cond': 'narrow'}
  {'exp': 'strength', 'rule': 'direct_read', 'seed': 1, 'ss': 0, 'N': 1000, 'real': 0.631, 'shuffled': 0.637, 'full': 0.672, 'strength_mean': 0.6855498552322388, 'cond': 'narrow'}
  {'exp': 'strength', 'rule': 'direct_read', 'seed': 1, 'ss': 1, 'N': 1000, 'real': 0.623, 'shuffled': 0.621, 'full': 0.656, 'strength_mean': 0.6863992214202881, 'cond': 'narrow'}
  {'exp': 'strength', 'rule': 'direct_read', 'seed': 1, 'ss': 2, 'N': 1000, 'real': 0.617, 'shuffled': 0.621, 'full': 0.673, 'strength_mean': 0.6846666932106018, 'cond': 'narrow'}
