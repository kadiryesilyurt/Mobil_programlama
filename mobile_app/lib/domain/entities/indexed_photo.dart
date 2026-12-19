import 'dart:typed_data';

class IndexedPhoto {
  const IndexedPhoto({
    required this.assetId,
    required this.filePath,
    required this.albumName,
    required this.takenAtMs,
    required this.modifiedAtMs,
    required this.width,
    required this.height,
    required this.modelVersion,
    this.latitude,
    this.longitude,
    this.locationLabel,
    this.embedding,
  });

  final String assetId;
  final String filePath;
  final String albumName;
  final int takenAtMs;
  final int modifiedAtMs;
  final int width;
  final int height;
  final String modelVersion;
  final double? latitude;
  final double? longitude;
  final String? locationLabel;
  final Float32List? embedding;
}

class ParsedSearchQuery {
  const ParsedSearchQuery({
    required this.rawPrompt,
    required this.semanticPrompt,
    this.startEpochMs,
    this.endEpochMs,
    this.albumHint,
    this.ftsTerms = const [],
  });

  final String rawPrompt;
  final String semanticPrompt;
  final int? startEpochMs;
  final int? endEpochMs;
  final String? albumHint;
  final List<String> ftsTerms;

  bool get hasStructuredCues =>
      startEpochMs != null ||
      endEpochMs != null ||
      albumHint != null ||
      ftsTerms.isNotEmpty;
}

class SearchResult {
  const SearchResult({
    required this.photo,
    required this.hybridScore,
    required this.semanticScore,
    required this.ftsScore,
    required this.exifScore,
  });

  final IndexedPhoto photo;
  final double hybridScore;
  final double semanticScore;
  final double ftsScore;
  final double exifScore;
}

class IndexingProgress {
  const IndexingProgress({
    required this.processed,
    required this.total,
    required this.isRunning,
    this.currentAlbum,
  });

  final int processed;
  final int total;
  final bool isRunning;
  final String? currentAlbum;

  double get ratio => total == 0 ? 0.0 : (processed / total).clamp(0.0, 1.0);
}
