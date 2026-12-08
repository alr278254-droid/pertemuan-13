
import pandas as pd
import numpy as np

df = pd.DataFrame({
    'Cabang': ['Jakarta', 'Jakarta', 'Jakarta', 'Surabaya', 'Surabaya', 'Bandung', ''],
    'Kategori': ['Elektronik', 'Elektronik', 'Fashion', 'Elektronik', 'Fashion', 'Fashion', 'Fashion'],
    'Penjualan': [1200, 800, 3000, 1500, 2000, 700, 1000]
})

print("DATA AWAL")
print(df)

print("====================================================================================")


df = df.replace(r'^\s*$', np.nan, regex=True)


df['Cabang'] = df['Cabang'].fillna('Tidak Diketahui').astype('string')


ringkasan = df.groupby(['Cabang', 'Kategori']).agg(
    total_omset=('Penjualan', 'sum'),
    rata_rata=('Penjualan', 'mean'),
    transaksi_unik=('Kategori', 'nunique')
).reset_index()

# Menampilkan hasil
print("HASIL RINGKASAN")
print(ringkasan)
