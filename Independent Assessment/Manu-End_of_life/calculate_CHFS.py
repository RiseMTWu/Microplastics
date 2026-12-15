"""Calculate national CHFS results. Requires numpy, pandas and openpyxl."""
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import Workbook

ROOT = Path(__file__).resolve().parent
DATA, OUTPUT = ROOT / 'data', ROOT / 'result'
OUTPUT.mkdir(exist_ok=True)
z_frame = pd.read_csv(DATA / 'national_z.csv', index_col=0)
sectors = z_frame.index.tolist()
assert z_frame.shape == (42, 42) and z_frame.columns.tolist() == sectors
x_frame = pd.read_csv(DATA / 'national_output.csv').set_index('sector')
assert x_frame.index.tolist() == sectors
x = x_frame['output'].to_numpy(float)
assert np.all(np.isfinite(x)) and np.all(x > 0)
parameters = pd.read_csv(DATA / 'product_parameters.csv')
assert len(parameters) == 150 and parameters['product_id'].is_unique
coefficients = pd.read_csv(DATA / 'plastic_input_coefficients.csv', index_col=0)
assert coefficients.columns.tolist() == sectors
a = coefficients.loc[parameters['product_id']].to_numpy(float)
filters = np.load(DATA / 'product_filters.npz', allow_pickle=False)
z = z_frame.to_numpy(float)
reduction = (a * parameters['price'].to_numpy(float)[:, None]).sum(axis=0) * x
z[11] -= np.where(z[11] != 0, reduction, 0)
A = z / x[None, :]
identity = np.eye(42)
cs, cm, ck = (np.zeros((150, 42)) for _ in range(3))
for k, row in parameters.iterrows():
    B = filters[row['filter_id']] * A
    m3 = identity - B
    m4 = identity - (1.0 - row['manufacturing_loss_rate']) * B
    prime = a[k] * (1.0 - row['production_loss_rate'])
    scrap = a[k] * row['production_loss_rate']
    q3 = np.linalg.solve(m3.T, prime)
    q4 = np.linalg.solve(m4.T, prime)
    qs = np.linalg.solve(m4.T, scrap)
    cs[k], cm[k], ck[k] = qs, q3 - q4, q4
filters.close()

categories = ['Packaging', 'Building and construction', 'Transportation', 'Electrical/electronic',
              'Industrial machinery', 'Consumer & institutional products', 'Textiles', 'Other']
assert set(parameters['application']) == set(categories)
target = pd.read_csv(DATA / 'national_household_demand.csv').set_index('sector')
assert target.index.tolist() == sectors
tiers = [f'Decile {i}' for i in range(1, 11)]
df = pd.read_csv(DATA / 'final_demand_CHFS.csv', index_col=0)
assert df.index.tolist() == sectors and df.columns.tolist() == tiers
f = df.to_numpy(float)
assert np.isfinite(f).all() and (f >= 0).all()
assert np.allclose(f.sum(axis=1), target['household_demand'].to_numpy(float), rtol=1e-9, atol=1e-4)
s, ml = (cs @ f).sum(axis=0), (cm @ f).sum(axis=0)
total = s + ml
sector_amount = (cs.sum(axis=0) + cm.sum(axis=0))[:, None] * f
macro_products = ck @ f
macro = np.vstack([macro_products[parameters['application'].to_numpy() == cat].sum(axis=0)
                   for cat in categories]).T
assert np.all(total > 0) and np.all(macro.sum(axis=1) > 0)
assert np.allclose(sector_amount.sum(axis=0), total, rtol=1e-11, atol=1e-12)
values = np.sort(total)
gini = float(2 * np.dot(np.arange(1, 11), values) / (10 * values.sum()) - 1.1)
tables = {
    'Manufacturing': [['Decile', 'Microplastic (10,000 t)', 'Share']] +
        [[tiers[i], float(total[i]), float(total[i] / total.sum())] for i in range(10)] + [['Gini', gini, None]],
    'S and ML': [['Decile', 'S (10,000 t)', 'ML (10,000 t)']] +
        [[tiers[i], float(s[i]), float(ml[i])] for i in range(10)],
    'Consumer sector amount': [['Sector', *tiers]] +
        [[sectors[i], *sector_amount[i].tolist()] for i in range(42)],
    'Consumer sector share': [['Sector', *tiers]] +
        [[sectors[i], *(sector_amount[i] / total).tolist()] for i in range(42)],
    'Application macro amount': [['Decile', *categories]] +
        [[tiers[i], *macro[i].tolist()] for i in range(10)],
    'Application macro share': [['Decile', *categories]] +
        [[tiers[i], *(macro[i] / macro[i].sum()).tolist()] for i in range(10)],
}

workbook = Workbook()
workbook.remove(workbook.active)
for name, rows in tables.items():
    sheet = workbook.create_sheet(name)
    for values in rows:
        sheet.append(values)

output_file = OUTPUT / 'CHFS_national_results.xlsx'
workbook.save(output_file)
print(output_file)

