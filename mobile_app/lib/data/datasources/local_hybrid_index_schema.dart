/// Yerel SQLite + FTS5 + Vektor BLOB indeks semasi.
class LocalHybridIndexSchema {
  const LocalHybridIndexSchema._();

  static const String dbName = 'tr_galeri_hybrid_index.db';
  static const int dbVersion = 1;

  static const List<String> createStatements = [
    '''
    CREATE TABLE IF NOT EXISTS indexed_photos (
      asset_id TEXT PRIMARY KEY,
      file_path TEXT NOT NULL,
      album_name TEXT NOT NULL,
      taken_at INTEGER NOT NULL,
      modified_at INTEGER NOT NULL,
      latitude REAL,
      longitude REAL,
      location_label TEXT,
      width INTEGER NOT NULL,
      height INTEGER NOT NULL,
      model_version TEXT NOT NULL,
      indexed_at INTEGER NOT NULL
    );
    ''',
    '''
    CREATE TABLE IF NOT EXISTS photo_embeddings (
      asset_id TEXT PRIMARY KEY,
      dim INTEGER NOT NULL,
      dtype TEXT NOT NULL,
      vector_blob BLOB NOT NULL,
      FOREIGN KEY (asset_id) REFERENCES indexed_photos(asset_id) ON DELETE CASCADE
    );
    ''',
    '''
    CREATE VIRTUAL TABLE IF NOT EXISTS photo_metadata_fts USING fts4(
      asset_id,
      searchable_text,
      notindexed=asset_id,
      tokenize=unicode61
    );
    ''',
    '''
    CREATE TABLE IF NOT EXISTS index_state (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL
    );
    ''',
    'CREATE INDEX IF NOT EXISTS idx_photos_taken_at ON indexed_photos(taken_at);',
    'CREATE INDEX IF NOT EXISTS idx_photos_album ON indexed_photos(album_name);',
  ];
}
