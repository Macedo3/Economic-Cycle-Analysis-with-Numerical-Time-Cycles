import pandas as pd
import os
from datetime import datetime
import sys
import numpy as np

# Adiciona mensagens de log detalhadas
print("Iniciando processo de mesclagem de datasets...")

# Define o diretório onde estão os arquivos
current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, 'dataset')
print(f"Diretório de dados: {data_dir}")

# Verifica se o diretório existe
if not os.path.exists(data_dir):
    print(f"Erro: Diretório {data_dir} não encontrado!")
    sys.exit(1)

# Função para processar cada arquivo e normalizar a coluna de data/ano
def process_file(file_path, date_col):
    print(f"Processando arquivo: {file_path}")
    
    try:
        # Verificar se o arquivo é o primeiro (contém uma citação)
        if 'USWAGE' in file_path:
            df = pd.read_csv(file_path, skiprows=1)
        else:
            df = pd.read_csv(file_path)
        
        print(f"  Colunas originais: {df.columns.tolist()}")
        
        # Remover aspas dos nomes das colunas se existirem
        df.columns = [col.strip('"') for col in df.columns]
        
        # Normalizar coluna de data
        if date_col in df.columns:
            # Formato "YYYY-MM-DD"
            if pd.api.types.is_string_dtype(df[date_col]) and '-' in str(df[date_col].iloc[0]):
                df['Year'] = df[date_col].apply(lambda x: int(str(x).split('-')[0]))
                # Remover a coluna date_col se não for Year
                if date_col != 'Year':
                    df = df.drop(columns=[date_col])
            else:  # Já é ano
                df['Year'] = df[date_col]
                # Remover a coluna date_col se não for Year
                if date_col != 'Year':
                    df = df.drop(columns=[date_col])
        elif 'Year' in df.columns:
            # Remover aspas se existirem
            df['Year'] = df['Year'].astype(str).str.strip('"')
            # Converter para inteiro
            df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
        else:
            print(f"Não foi possível encontrar coluna de data em {file_path}")
            return None
        
        # Verificar e remover linhas com Year nulo
        df = df.dropna(subset=['Year'])
        
        # Remover valores duplicados (manter a primeira ocorrência)
        if df.duplicated(subset=['Year']).any():
            print(f"  Aviso: Encontradas linhas duplicadas para o mesmo ano em {file_path}")
            df = df.drop_duplicates(subset=['Year'], keep='first')
        
        # Definir Year como índice
        df = df.set_index('Year')
        
        # Renomear colunas para incluir prefixo do arquivo para evitar conflitos
        prefix = os.path.basename(file_path).split('_')[0].replace('.csv', '')
        new_columns = {}
        for col in df.columns:
            if col != 'Year':
                new_columns[col] = f"{prefix}_{col}"
        
        # Renomear as colunas usando o método rename que é mais seguro
        df = df.rename(columns=new_columns)
        
        print(f"  Processado com sucesso. Colunas finais: {df.columns.tolist()}")
        return df
        
    except Exception as e:
        print(f"  Erro ao processar {file_path}: {str(e)}")
        return None

# Lista de arquivos CSV e suas colunas de data
files_info = [
    ('INTERESTRATE_1871-2024.csv', 'Year'),
    ('POPTOTUSA647NWDB.csv', 'observation_date'),
    ('UNRATE.csv', 'observation_date'),
    ('USCPI_1871-2024.csv', 'Year'),
    ('USGDP_1871-2024 (1).csv', 'Year'),
    ('USWAGE_1871-2024.csv', 'Year')
]

# Verificar se todos os arquivos existem
for file_name, _ in files_info:
    file_path = os.path.join(data_dir, file_name)
    if not os.path.exists(file_path):
        print(f"Erro: Arquivo {file_path} não encontrado!")
    else:
        print(f"Arquivo encontrado: {file_path}")

# Processar cada arquivo
dataframes = []
for file_name, date_col in files_info:
    file_path = os.path.join(data_dir, file_name)
    df = process_file(file_path, date_col)
    if df is not None:
        dataframes.append(df)
        print(f"Dataframe adicionado: {file_name} com forma {df.shape}")
    else:
        print(f"Falha ao processar {file_name}, pulando...")

# Verificar se temos dataframes para mesclar
if not dataframes:
    print("Erro: Nenhum dataframe válido para mesclar!")
    sys.exit(1)

print(f"Total de dataframes para mesclar: {len(dataframes)}")

# Para arquivos com dados mensais, vamos agregá-los por ano para fazer o merge
for i in range(len(dataframes)):
    try:
        print(f"Verificando dataframe {i} para agregação anual...")
        
        # Alguns índices podem ser mistos (strings e números)
        # Tentamos converter para string para verificar se há traços (-)
        has_dash = False
        for idx in dataframes[i].index[:10]:  # Verificamos apenas os 10 primeiros elementos
            if isinstance(idx, str) and '-' in idx:
                has_dash = True
                break
        
        if has_dash:
            print(f"  Encontrado formato de data. Agregando dataframe {i} por ano...")
            # Extrair o ano da data e calcular a média anual
            temp_df = dataframes[i].copy()
            temp_df = temp_df.reset_index()
            # Garantir que a coluna index seja string
            temp_df['Year'] = temp_df['Year'].astype(str)
            # Extrair o ano da data
            temp_df['Year'] = temp_df['Year'].str.split('-').str[0].astype(int)
            # Agrupar e calcular média
            dataframes[i] = temp_df.groupby('Year').mean()
            print(f"  Agregação concluída com forma {dataframes[i].shape}")
    except Exception as e:
        print(f"Erro ao agregar dataframe {i}: {str(e)}")

# Merge de todos os dataframes
try:
    merged_df = dataframes[0]
    print("Iniciando o processo de merge...")
    
    for i, df in enumerate(dataframes[1:], 1):
        print(f"Mesclando dataframe {i} de {len(dataframes)-1}...")
        
        # Adicionar sufixo para evitar conflito de colunas
        merged_df = merged_df.join(df, how='outer', lsuffix='_left', rsuffix='_right')
        
        # Remover colunas duplicadas (apenas manter uma delas)
        duplicate_cols = [col for col in merged_df.columns if col.endswith('_left') and col.replace('_left', '_right') in merged_df.columns]
        for col in duplicate_cols:
            right_col = col.replace('_left', '_right')
            # Combinar os valores não nulos
            merged_df[col] = merged_df[col].combine_first(merged_df[right_col])
            # Renomear para remover o sufixo
            merged_df = merged_df.rename(columns={col: col.replace('_left', '')})
            # Remover a coluna duplicada
            merged_df = merged_df.drop(columns=[right_col])
        
        print(f"  Forma após mesclagem: {merged_df.shape}")
    
    # Resetar o índice para ter Year como coluna
    merged_df = merged_df.reset_index()
    
    # Garantir que a coluna Year seja numérica para ordenação correta
    merged_df['Year'] = pd.to_numeric(merged_df['Year'], errors='coerce')
    
    # Remover duplicatas com base na coluna Year
    if merged_df.duplicated(subset=['Year']).any():
        print(f"Aviso: Encontradas linhas duplicadas para o mesmo ano no dataset final")
        merged_df = merged_df.drop_duplicates(subset=['Year'], keep='first')
    
    # Ordenar por ano
    merged_df = merged_df.sort_values('Year')
    
    # Converter Year para string para o CSV final se necessário
    merged_df['Year'] = merged_df['Year'].astype(str)
    
    print("Mesclagem concluída com sucesso!")
    
except Exception as e:
    print(f"Erro durante o merge: {str(e)}")
    sys.exit(1)

# Ordenar por ano
merged_df = merged_df.sort_values('Year')

# Salvar o arquivo mesclado
output_path = os.path.join(current_dir, 'dataset.csv')
try:
    merged_df.to_csv(output_path, index=False)
    print(f"Arquivo mesclado salvo com sucesso em: {output_path}")
    print(f"Forma do dataset final: {merged_df.shape}")
    print(f"Colunas: {merged_df.columns.tolist()}")
    print(f"Período: {merged_df['Year'].min()} - {merged_df['Year'].max()}")
except Exception as e:
    print(f"Erro ao salvar o arquivo: {str(e)}")
