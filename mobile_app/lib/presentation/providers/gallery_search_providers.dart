import 'dart:async';
import 'dart:convert';

import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../data/datasources/gallery_data_source.dart';
import '../../data/datasources/local_hybrid_index_store.dart';
import '../../data/ml/onnx_inference_engine_impl.dart';
import '../../data/repositories/hybrid_gallery_repository_impl.dart';
import '../../domain/entities/indexed_photo.dart';

final localIndexStoreProvider = Provider<LocalHybridIndexStore>((ref) {
  final store = LocalHybridIndexStore();
  ref.onDispose(() => store.close());
  return store;
});

final onnxEngineProvider = Provider<OnnxInferenceEngineImpl>((ref) {
  final engine = OnnxInferenceEngineImpl();
  ref.onDispose(() => engine.dispose());
  return engine;
});

final galleryDataSourceProvider = Provider<GalleryDataSource>((ref) {
  return GalleryDataSource();
});

final hybridRepositoryProvider = Provider<HybridGalleryRepositoryImpl>((ref) {
  return HybridGalleryRepositoryImpl(
    store: ref.watch(localIndexStoreProvider),
    engine: ref.watch(onnxEngineProvider),
    galleryDataSource: ref.watch(galleryDataSourceProvider),
  );
});

class GallerySearchState {
  const GallerySearchState({
    this.indexedCount = 0,
    this.storageStats,
    this.indexingProgress = const IndexingProgress(
      processed: 0,
      total: 0,
      isRunning: false,
    ),
    this.isSearching = false,
    this.isBenchmarking = false,
    this.activeQuery = '',
    this.similarSourceId,
    this.selectedAlbum,
    this.results = const [],
    this.lastSearchTelemetry,
    this.lastIndexingTelemetry,
    this.benchmarkRuns = const [],
    this.errorMessage,
  });

  final int indexedCount;
  final IndexStorageStats? storageStats;
  final IndexingProgress indexingProgress;
  final bool isSearching;
  final bool isBenchmarking;
  final String activeQuery;
  final String? similarSourceId;
  final String? selectedAlbum;
  final List<SearchResult> results;
  final SearchTelemetry? lastSearchTelemetry;
  final IndexingTelemetry? lastIndexingTelemetry;
  final List<SearchTelemetry> benchmarkRuns;
  final String? errorMessage;

  List<SearchResult> get filteredResults {
    if (selectedAlbum == null) return results;
    return results.where((r) => r.photo.albumName == selectedAlbum).toList();
  }

  List<String> get resultAlbums {
    final set = <String>{};
    for (final r in results) {
      set.add(r.photo.albumName);
    }
    return set.toList()..sort();
  }

  GallerySearchState copyWith({
    int? indexedCount,
    IndexStorageStats? storageStats,
    IndexingProgress? indexingProgress,
    bool? isSearching,
    bool? isBenchmarking,
    String? activeQuery,
    String? similarSourceId,
    bool clearSimilarSource = false,
    String? selectedAlbum,
    bool clearSelectedAlbum = false,
    List<SearchResult>? results,
    SearchTelemetry? lastSearchTelemetry,
    IndexingTelemetry? lastIndexingTelemetry,
    List<SearchTelemetry>? benchmarkRuns,
    String? errorMessage,
    bool clearError = false,
  }) {
    return GallerySearchState(
      indexedCount: indexedCount ?? this.indexedCount,
      storageStats: storageStats ?? this.storageStats,
      indexingProgress: indexingProgress ?? this.indexingProgress,
      isSearching: isSearching ?? this.isSearching,
      isBenchmarking: isBenchmarking ?? this.isBenchmarking,
      activeQuery: activeQuery ?? this.activeQuery,
      similarSourceId: clearSimilarSource
          ? null
          : (similarSourceId ?? this.similarSourceId),
      selectedAlbum:
          clearSelectedAlbum ? null : (selectedAlbum ?? this.selectedAlbum),
      results: results ?? this.results,
      lastSearchTelemetry: lastSearchTelemetry ?? this.lastSearchTelemetry,
      lastIndexingTelemetry:
          lastIndexingTelemetry ?? this.lastIndexingTelemetry,
      benchmarkRuns: benchmarkRuns ?? this.benchmarkRuns,
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
    );
  }
}

class GallerySearchNotifier extends StateNotifier<GallerySearchState> {
  GallerySearchNotifier(this._repo) : super(const GallerySearchState());

  final HybridGalleryRepositoryImpl _repo;
  StreamSubscription<IndexingProgress>? _indexSub;

  static const List<String> standardBenchmarkQueries = [
    'sahilde koşan köpek',
    'geçen yaz gün batımı',
    'ekran görüntüsü',
    'kahve ve masa',
    '2025 doğa manzarası',
  ];

  Future<void> loadInitialStats() async {
    try {
      final stats = await _repo.getStorageStats();
      state = state.copyWith(
        indexedCount: stats.indexedCount,
        storageStats: stats,
        clearError: true,
      );
    } catch (e) {
      state = state.copyWith(errorMessage: 'İndeks durumu okunamadı: $e');
    }
  }

  Future<void> startIncrementalIndexing() async {
    if (state.indexingProgress.isRunning) return;
    state = state.copyWith(
      clearError: true,
      indexingProgress: const IndexingProgress(
        processed: 0,
        total: 0,
        isRunning: true,
      ),
    );

    await _indexSub?.cancel();
    _indexSub = _repo.runIncrementalIndexing().listen(
      (progress) {
        state = state.copyWith(
          indexingProgress: progress,
          indexedCount: progress.processed > state.indexedCount
              ? progress.processed
              : state.indexedCount,
        );
      },
      onError: (Object err) {
        state = state.copyWith(
          indexingProgress: const IndexingProgress(
            processed: 0,
            total: 0,
            isRunning: false,
          ),
          errorMessage: 'İndeksleme hatası: $err',
        );
      },
      onDone: () async {
        final stats = await _repo.getStorageStats();
        state = state.copyWith(
          indexedCount: stats.indexedCount,
          storageStats: stats,
          lastIndexingTelemetry: _repo.lastIndexingTelemetry,
          indexingProgress: IndexingProgress(
            processed: stats.indexedCount,
            total: stats.indexedCount,
            isRunning: false,
          ),
        );
      },
    );
  }

  void stopIndexing() {
    _repo.requestCancelIndexing();
  }

  Future<void> search(String prompt) async {
    final trimmed = prompt.trim();
    if (trimmed.isEmpty) {
      state = state.copyWith(
        activeQuery: '',
        results: const [],
        clearSelectedAlbum: true,
        clearSimilarSource: true,
        clearError: true,
      );
      return;
    }

    state = state.copyWith(
      isSearching: true,
      activeQuery: trimmed,
      clearSelectedAlbum: true,
      clearSimilarSource: true,
      clearError: true,
    );

    try {
      final results = await _repo.searchByTurkishPrompt(trimmed, topK: 60);
      state = state.copyWith(
        isSearching: false,
        results: results,
        lastSearchTelemetry: _repo.lastSearchTelemetry,
      );
    } catch (e) {
      state = state.copyWith(
        isSearching: false,
        errorMessage: 'Arama hatası: $e',
      );
    }
  }

  Future<void> findSimilar(String assetId) async {
    state = state.copyWith(
      isSearching: true,
      similarSourceId: assetId,
      activeQuery: 'Benzer fotoğraflar',
      clearSelectedAlbum: true,
      clearError: true,
    );

    try {
      final results = await _repo.searchSimilarPhotos(assetId, topK: 40);
      state = state.copyWith(isSearching: false, results: results);
    } catch (e) {
      state = state.copyWith(
        isSearching: false,
        errorMessage: 'Benzerlik arama hatası: $e',
      );
    }
  }

  void selectAlbumFilter(String? album) {
    if (album == null) {
      state = state.copyWith(clearSelectedAlbum: true);
    } else {
      state = state.copyWith(selectedAlbum: album);
    }
  }

  Future<void> runDeviceBenchmark() async {
    if (state.isBenchmarking) return;
    state = state.copyWith(isBenchmarking: true, clearError: true);
    final runs = <SearchTelemetry>[];
    try {
      for (final query in standardBenchmarkQueries) {
        await _repo.searchByTurkishPrompt(query, topK: 50);
        if (_repo.lastSearchTelemetry != null) {
          runs.add(_repo.lastSearchTelemetry!);
        }
      }
      final stats = await _repo.getStorageStats();
      state = state.copyWith(
        isBenchmarking: false,
        benchmarkRuns: runs,
        storageStats: stats,
        indexedCount: stats.indexedCount,
      );
    } catch (e) {
      state = state.copyWith(
        isBenchmarking: false,
        errorMessage: 'Benchmark hatası: $e',
      );
    }
  }

  String exportBenchmarkJson() {
    final runs = state.benchmarkRuns;
    final avgTotal = runs.isEmpty
        ? 0.0
        : runs.map((e) => e.totalMs).reduce((a, b) => a + b) / runs.length;
    final avgTextInf = runs.isEmpty
        ? 0.0
        : runs.map((e) => e.textInferenceMs).reduce((a, b) => a + b) /
            runs.length;
    final payload = {
      'indexed_photos': state.indexedCount,
      'db_size_mb':
          ((state.storageStats?.dbSizeBytes ?? 0) / (1024 * 1024)).toStringAsFixed(2),
      'indexing_photos_per_sec':
          state.lastIndexingTelemetry?.photosPerSecond.toStringAsFixed(2),
      'avg_total_search_ms': double.parse(avgTotal.toStringAsFixed(2)),
      'avg_text_onnx_ms': double.parse(avgTextInf.toStringAsFixed(2)),
      'runs': runs
          .map(
            (r) => {
              'prompt': r.prompt,
              'tokenize_ms': double.parse(r.tokenizeMs.toStringAsFixed(2)),
              'text_onnx_ms': double.parse(r.textInferenceMs.toStringAsFixed(2)),
              'fts_ms': double.parse(r.ftsMs.toStringAsFixed(2)),
              'rank_ms': double.parse(r.rankMs.toStringAsFixed(2)),
              'total_ms': double.parse(r.totalMs.toStringAsFixed(2)),
              'candidates': r.candidateCount,
            },
          )
          .toList(),
    };
    return const JsonEncoder.withIndent('  ').convert(payload);
  }

  Future<void> clearIndex() async {
    await _repo.clearIndex();
    final stats = await _repo.getStorageStats();
    state = state.copyWith(
      indexedCount: 0,
      storageStats: stats,
      results: const [],
      activeQuery: '',
      benchmarkRuns: const [],
      clearSelectedAlbum: true,
      clearSimilarSource: true,
      clearError: true,
    );
  }

  @override
  void dispose() {
    _indexSub?.cancel();
    super.dispose();
  }
}

final gallerySearchProvider =
    StateNotifierProvider<GallerySearchNotifier, GallerySearchState>((ref) {
  final repo = ref.watch(hybridRepositoryProvider);
  return GallerySearchNotifier(repo);
});
