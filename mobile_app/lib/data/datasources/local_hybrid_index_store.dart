import 'dart:io';
import 'dart:typed_data';

import 'package:path/path.dart' as p;
import 'package:sqflite/sqflite.dart';

import '../../core/utils/vector_math.dart';
import '../../domain/entities/indexed_photo.dart';
import 'local_hybrid_index_schema.dart';

class IndexStorageStats {
  const IndexStorageStats({
    required this.indexedCount,
    required this.dbSizeBytes,
    required this.albumCounts,
  });

  final int indexedCount;
  final int dbSizeBytes;
  final Map<String, int> albumCounts;
}

/// SQLite + FTS5 + Vektor BLOB + RAM onbellekli yerel hibrit indeks deposu.
class LocalHybridIndexStore {
  LocalHybridIndexStore({this.dbPathOverride});

  final String? dbPathOverride;
  Database? _db;
  List<IndexedPhoto>? _ramCache;

  Future<Database> _getDb() async {
    if (_db != null) return _db!;
    final dbPath = dbPathOverride ??
        p.join(await getDatabasesPath(), LocalHybridIndexSchema.dbName);

    _db = await openDatabase(
      dbPath,
      version: LocalHybridIndexSchema.dbVersion,
      onConfigure: (db) async {
        await db.execute('PRAGMA foreign_keys = ON;');
      },
      onCreate: (db, version) async {
        for (final stmt in LocalHybridIndexSchema.createStatements) {
          await db.execute(stmt);
        }
      },
    );
    return _db!;
  }

  Future<Map<String, int>> getExistingModifiedMap(String modelVersion) async {
    final db = await _getDb();
    final rows = await db.query(
      'indexed_photos',
      columns: ['asset_id', 'modified_at', 'model_version'],
    );
    final map = <String, int>{};
    for (final row in rows) {
      if (row['model_version'] == modelVersion) {
        map[row['asset_id'] as String] = row['modified_at'] as int;
      }
    }
    return map;
  }

  Future<void> upsertPhoto({
    required IndexedPhoto photo,
    required Float32List embedding,
    required String searchableMetadataText,
  }) async {
    final db = await _getDb();
    final nowMs = DateTime.now().millisecondsSinceEpoch;
    final normVec = VectorMath.l2Normalize(embedding);
    final blob = VectorMath.float32ToBytes(normVec);

    await db.transaction((txn) async {
      await txn.insert(
        'indexed_photos',
        {
          'asset_id': photo.assetId,
          'file_path': photo.filePath,
          'album_name': photo.albumName,
          'taken_at': photo.takenAtMs,
          'modified_at': photo.modifiedAtMs,
          'latitude': photo.latitude,
          'longitude': photo.longitude,
          'location_label': photo.locationLabel,
          'width': photo.width,
          'height': photo.height,
          'model_version': photo.modelVersion,
          'indexed_at': nowMs,
        },
        conflictAlgorithm: ConflictAlgorithm.replace,
      );

      await txn.insert(
        'photo_embeddings',
        {
          'asset_id': photo.assetId,
          'dim': normVec.length,
          'dtype': 'float32',
          'vector_blob': blob,
        },
        conflictAlgorithm: ConflictAlgorithm.replace,
      );

      await txn.delete(
        'photo_metadata_fts',
        where: 'asset_id = ?',
        whereArgs: [photo.assetId],
      );
      await txn.insert(
        'photo_metadata_fts',
        {
          'asset_id': photo.assetId,
          'searchable_text': searchableMetadataText,
        },
      );
    });
    _ramCache = null;
  }

  Future<int> deleteRemovedAssets(Set<String> activeAssetIds) async {
    final db = await _getDb();
    final rows = await db.query('indexed_photos', columns: ['asset_id']);
    final staleIds = <String>[];
    for (final row in rows) {
      final id = row['asset_id'] as String;
      if (!activeAssetIds.contains(id)) {
        staleIds.add(id);
      }
    }
    if (staleIds.isEmpty) return 0;

    await db.transaction((txn) async {
      for (final id in staleIds) {
        await txn.delete(
          'indexed_photos',
          where: 'asset_id = ?',
          whereArgs: [id],
        );
        await txn.delete(
          'photo_metadata_fts',
          where: 'asset_id = ?',
          whereArgs: [id],
        );
      }
    });
    _ramCache = null;
    return staleIds.length;
  }

  /// Tum indekslenmis fotograflari ve 512-d vektorlerini RAM onbellegine yukler.
  Future<List<IndexedPhoto>> loadAllIndexedPhotos({bool forceReload = false}) async {
    if (_ramCache != null && !forceReload) return _ramCache!;
    final db = await _getDb();
    final rows = await db.rawQuery('''
      SELECT p.asset_id, p.file_path, p.album_name, p.taken_at, p.modified_at,
             p.latitude, p.longitude, p.location_label, p.width, p.height,
             p.model_version, e.vector_blob
      FROM indexed_photos p
      INNER JOIN photo_embeddings e ON p.asset_id = e.asset_id
      ORDER BY p.taken_at DESC
    ''');

    final list = <IndexedPhoto>[];
    for (final row in rows) {
      final blob = row['vector_blob'] as Uint8List;
      list.add(
        IndexedPhoto(
          assetId: row['asset_id'] as String,
          filePath: row['file_path'] as String,
          albumName: row['album_name'] as String,
          takenAtMs: row['taken_at'] as int,
          modifiedAtMs: row['modified_at'] as int,
          latitude: (row['latitude'] as num?)?.toDouble(),
          longitude: (row['longitude'] as num?)?.toDouble(),
          locationLabel: row['location_label'] as String?,
          width: row['width'] as int,
          height: row['height'] as int,
          modelVersion: row['model_version'] as String,
          embedding: VectorMath.bytesToFloat32(blob),
        ),
      );
    }
    _ramCache = list;
    return list;
  }

  /// SQLite FTS4 uzerinden eslesen metadata kayitlarini [0.0, 1.0] araliginda skorlar.
  Future<Map<String, double>> searchFtsScores(List<String> terms) async {
    final cleaned = terms
        .map((t) => t.replaceAll(RegExp(r'[^a-zA-Z0-9çğıöşüÇĞİÖŞÜ]'), '').trim())
        .where((t) => t.length >= 2)
        .toSet()
        .toList();
    if (cleaned.isEmpty) return const {};

    final db = await _getDb();
    final ftsQuery = cleaned.map((t) => '$t*').join(' OR ');

    try {
      final rows = await db.rawQuery(
        '''
        SELECT asset_id, searchable_text
        FROM photo_metadata_fts
        WHERE photo_metadata_fts MATCH ?
        LIMIT 300
        ''',
        [ftsQuery],
      );
      if (rows.isEmpty) return const {};

      final scores = <String, double>{};
      for (final row in rows) {
        final id = row['asset_id'] as String;
        final text = ((row['searchable_text'] as String?) ?? '').toLowerCase();
        int matched = 0;
        for (final term in cleaned) {
          if (text.contains(term.toLowerCase())) {
            matched++;
          }
        }
        final ratio = (matched / cleaned.length).clamp(0.25, 1.0);
        scores[id] = ratio;
      }
      return scores;
    } catch (_) {
      return const {};
    }
  }

  Future<int> getIndexedCount() async {
    final db = await _getDb();
    final res = await db.rawQuery('SELECT COUNT(*) AS cnt FROM indexed_photos');
    return Sqflite.firstIntValue(res) ?? 0;
  }

  Future<IndexStorageStats> getStats() async {
    final db = await _getDb();
    final count = await getIndexedCount();
    final albumRows = await db.rawQuery(
      'SELECT album_name, COUNT(*) AS cnt FROM indexed_photos GROUP BY album_name ORDER BY cnt DESC',
    );
    final albumCounts = <String, int>{};
    for (final row in albumRows) {
      albumCounts[row['album_name'] as String] = (row['cnt'] as num).toInt();
    }

    int dbSize = 0;
    final dbFile = File(db.path);
    if (await dbFile.exists()) {
      dbSize = await dbFile.length();
    }
    return IndexStorageStats(
      indexedCount: count,
      dbSizeBytes: dbSize,
      albumCounts: albumCounts,
    );
  }

  Future<void> clearAll() async {
    final db = await _getDb();
    await db.transaction((txn) async {
      await txn.delete('photo_embeddings');
      await txn.delete('photo_metadata_fts');
      await txn.delete('indexed_photos');
    });
    _ramCache = null;
  }

  Future<void> close() async {
    await _db?.close();
    _db = null;
    _ramCache = null;
  }
}
