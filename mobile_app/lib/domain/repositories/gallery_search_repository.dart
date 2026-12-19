import '../entities/indexed_photo.dart';

/// Arka plan on-indeksleme deposu sozlesmesi.
abstract class GalleryIndexRepository {
  Stream<IndexingProgress> runIncrementalIndexing();
  Future<int> getIndexedCount();
  Future<void> clearIndex();
}

/// ML Kit'siz yerel hibrit arama sozlesmesi.
abstract class GallerySearchRepository {
  Future<List<SearchResult>> searchByTurkishPrompt(
    String prompt, {
    int topK = 50,
  });

  Future<List<SearchResult>> searchSimilarPhotos(
    String assetId, {
    int topK = 30,
  });
}
