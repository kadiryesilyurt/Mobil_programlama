import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import '../../core/config/app_config.dart';
import '../../domain/entities/indexed_photo.dart';
import '../../domain/repositories/gallery_search_repository.dart';
import '../datasources/gallery_data_source.dart';
import '../datasources/local_hybrid_index_store.dart';
import '../ml/image_preprocessor.dart';
import '../ml/onnx_inference_engine.dart';
import '../ml/onnx_inference_engine_impl.dart';
import '../ml/turkish_wordpiece_tokenizer.dart';
import '../services/hybrid_ranker.dart';
import '../services/turkish_query_parser.dart';

class SearchTelemetry {
  const SearchTelemetry({
    required this.prompt,
    required this.tokenizeMs,
    required this.textInferenceMs,
    required this.ftsMs,
    required this.rankMs,
    required this.totalMs,
    required this.candidateCount,
  });

  final String prompt;
  final double tokenizeMs;
  final double textInferenceMs;
  final double ftsMs;
  final double rankMs;
  final double totalMs;
  final int candidateCount;
}

class IndexingTelemetry {
  const IndexingTelemetry({
    required this.newlyIndexed,
    required this.skippedUnchanged,
    required this.removedStale,
    required this.elapsedSeconds,
  });

  final int newlyIndexed;
  final int skippedUnchanged;
  final int removedStale;
  final double elapsedSeconds;

  double get photosPerSecond =>
      elapsedSeconds <= 0 ? 0.0 : newlyIndexed / elapsedSeconds;
}

/// Ana uygulama deposu: Arka plan artimli on-indeksleme + ML Kit'siz Turkce hibrit arama.
class HybridGalleryRepositoryImpl
    implements GalleryIndexRepository, GallerySearchRepository {
  HybridGalleryRepositoryImpl({
    required LocalHybridIndexStore store,
    required OnnxInferenceEngine engine,
    required GalleryDataSource galleryDataSource,
    TurkishWordPieceTokenizer? tokenizer,
    TurkishQueryParser queryParser = const TurkishQueryParser(),
    HybridRanker ranker = const HybridRanker(),
  })  : _store = store,
        _engine = engine,
        _gallery = galleryDataSource,
        _tokenizer = tokenizer,
        _queryParser = queryParser,
        _ranker = ranker;

  final LocalHybridIndexStore _store;
  final OnnxInferenceEngine _engine;
  final GalleryDataSource _gallery;
  TurkishWordPieceTokenizer? _tokenizer;
  final TurkishQueryParser _queryParser;
  final HybridRanker _ranker;

  bool _cancelRequested = false;
  SearchTelemetry? lastSearchTelemetry;
  IndexingTelemetry? lastIndexingTelemetry;

  void requestCancelIndexing() {
    _cancelRequested = true;
  }

  Future<TurkishWordPieceTokenizer> _ensureTokenizer() async {
    if (_tokenizer != null) return _tokenizer!;
    final vocabText = await rootBundle.loadString(AppConfig.vocabAsset);
    _tokenizer = TurkishWordPieceTokenizer.fromVocabText(vocabText);
    return _tokenizer!;
  }

  @override
  Stream<IndexingProgress> runIncrementalIndexing() async* {
    _cancelRequested = false;
    final sw = Stopwatch()..start();

    final hasPerm = await _gallery.requestGalleryPermission();
    if (!hasPerm) {
      yield const IndexingProgress(processed: 0, total: 0, isRunning: false);
      return;
    }

    await _engine.initialize();
    final allPhotos = await _gallery.fetchAllGalleryPhotos();
    final activeIds = allPhotos.map((e) => e.assetId).toSet();
    final removedCount = await _store.deleteRemovedAssets(activeIds);

    final existingMap = await _store.getExistingModifiedMap(
      AppConfig.modelVersion,
    );
    final pending = allPhotos
        .where((p) => existingMap[p.assetId] != p.modifiedAtMs)
        .toList();

    final skipped = allPhotos.length - pending.length;
    if (pending.isEmpty) {
      sw.stop();
      lastIndexingTelemetry = IndexingTelemetry(
        newlyIndexed: 0,
        skippedUnchanged: skipped,
        removedStale: removedCount,
        elapsedSeconds: sw.elapsedMilliseconds / 1000.0,
      );
      yield IndexingProgress(
        processed: allPhotos.length,
        total: allPhotos.length,
        isRunning: false,
      );
      return;
    }

    int newlyIndexed = 0;
    yield IndexingProgress(
      processed: skipped,
      total: allPhotos.length,
      isRunning: true,
      currentAlbum: pending.first.albumName,
    );

    for (final rec in pending) {
      if (_cancelRequested) break;

      try {
        final thumbBytes = await _gallery.readThumbnailBytes(rec.entity);
        if (thumbBytes == null || thumbBytes.isEmpty) continue;

        // 256x256 CHW [0,1] on-isleme arka plan Isolate'de yapilir
        final chwTensor = await compute(preprocessImageBytesToChw, thumbBytes);
        if (chwTensor == null) continue;

        final embedding = await _engine.encodeImageTensor(chwTensor);
        final filePath = await _gallery.resolveFilePath(rec.entity);
        final latLng = await _gallery.readLatLng(rec.entity);

        final indexedPhoto = IndexedPhoto(
          assetId: rec.assetId,
          filePath: filePath,
          albumName: rec.albumName,
          takenAtMs: rec.takenAtMs,
          modifiedAtMs: rec.modifiedAtMs,
          latitude: latLng?.latitude,
          longitude: latLng?.longitude,
          width: rec.width,
          height: rec.height,
          modelVersion: AppConfig.modelVersion,
          embedding: embedding,
        );

        final searchableMeta = GalleryDataSource.buildSearchableMetadata(
          albumName: rec.albumName,
          takenAtMs: rec.takenAtMs,
        );

        await _store.upsertPhoto(
          photo: indexedPhoto,
          embedding: embedding,
          searchableMetadataText: searchableMeta,
        );
        newlyIndexed++;
      } catch (_) {
        // Bozuk veya okunamayan tekil gorsel indeksleme hattini durdurmaz
      }

      yield IndexingProgress(
        processed: skipped + newlyIndexed,
        total: allPhotos.length,
        isRunning: true,
        currentAlbum: rec.albumName,
      );
    }

    // Indeksleme bitince gorsel model bellegini serbest birak (arama icin gerekmez)
    if (_engine is OnnxInferenceEngineImpl) {
      _engine.releaseVisionSession();
    }

    sw.stop();
    lastIndexingTelemetry = IndexingTelemetry(
      newlyIndexed: newlyIndexed,
      skippedUnchanged: skipped,
      removedStale: removedCount,
      elapsedSeconds: sw.elapsedMilliseconds / 1000.0,
    );

    yield IndexingProgress(
      processed: skipped + newlyIndexed,
      total: allPhotos.length,
      isRunning: false,
    );
  }

  @override
  Future<List<SearchResult>> searchByTurkishPrompt(
    String prompt, {
    int topK = 50,
  }) async {
    final trimmed = prompt.trim();
    if (trimmed.isEmpty) return const [];

    final totalSw = Stopwatch()..start();

    // 1) Yapisal Turkce sorgu ayristirma + WordPiece tokenizasyon (ML Kit YOK!)
    final tokSw = Stopwatch()..start();
    final parsed = _queryParser.parse(trimmed);
    final tokenizer = await _ensureTokenizer();
    final tokenInput = tokenizer.encode(
      parsed.semanticPrompt,
      maxLength: AppConfig.maxTextTokens,
    );
    tokSw.stop();

    // 2) Yerel damitilmis Turkce metin kodlayici (ONNX)
    final infSw = Stopwatch()..start();
    final queryEmbedding = await _engine.encodeTurkishText(tokenInput);
    infSw.stop();

    // 3) Opsiyonel SQLite FTS5 metadata skoru
    final ftsSw = Stopwatch()..start();
    final ftsTerms = <String>[
      ...parsed.ftsTerms,
      ...parsed.semanticPrompt.split(' ').where((w) => w.length >= 3),
    ];
    final ftsScores = await _store.searchFtsScores(ftsTerms);
    ftsSw.stop();

    // 4) Onceden indekslenmis vektor matrisi uzerinde hibrit siralama
    final rankSw = Stopwatch()..start();
    final candidates = await _store.loadAllIndexedPhotos();
    final results = _ranker.rank(
      queryEmbedding: queryEmbedding,
      parsedQuery: parsed,
      candidates: candidates,
      ftsNormalizedScores: ftsScores,
      topK: topK,
    );
    rankSw.stop();
    totalSw.stop();

    lastSearchTelemetry = SearchTelemetry(
      prompt: trimmed,
      tokenizeMs: tokSw.elapsedMicroseconds / 1000.0,
      textInferenceMs: infSw.elapsedMicroseconds / 1000.0,
      ftsMs: ftsSw.elapsedMicroseconds / 1000.0,
      rankMs: rankSw.elapsedMicroseconds / 1000.0,
      totalMs: totalSw.elapsedMicroseconds / 1000.0,
      candidateCount: candidates.length,
    );

    return results;
  }

  @override
  Future<List<SearchResult>> searchSimilarPhotos(
    String assetId, {
    int topK = 30,
  }) async {
    final candidates = await _store.loadAllIndexedPhotos();
    IndexedPhoto? target;
    for (final photo in candidates) {
      if (photo.assetId == assetId) {
        target = photo;
        break;
      }
    }
    if (target == null || target.embedding == null) return const [];

    final others = candidates.where((p) => p.assetId != assetId).toList();
    return _ranker.rank(
      queryEmbedding: target.embedding!,
      parsedQuery: const ParsedSearchQuery(
        rawPrompt: '',
        semanticPrompt: '',
      ),
      candidates: others,
      topK: topK,
    );
  }

  @override
  Future<int> getIndexedCount() => _store.getIndexedCount();

  Future<IndexStorageStats> getStorageStats() => _store.getStats();

  @override
  Future<void> clearIndex() => _store.clearAll();
}
