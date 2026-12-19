import 'dart:typed_data';

import '../../core/config/app_config.dart';
import '../../core/utils/vector_math.dart';
import '../../domain/entities/indexed_photo.dart';

/// Semantik kosinus benzerligi + FTS5 + EXIF tarih/album sinyallerini birlestiren siralayici.
class HybridRanker {
  const HybridRanker({
    this.semanticWeight = AppConfig.semanticWeight,
    this.ftsWeight = AppConfig.ftsWeight,
    this.exifWeight = AppConfig.exifWeight,
  });

  final double semanticWeight;
  final double ftsWeight;
  final double exifWeight;

  List<SearchResult> rank({
    required Float32List queryEmbedding,
    required ParsedSearchQuery parsedQuery,
    required List<IndexedPhoto> candidates,
    Map<String, double> ftsNormalizedScores = const {},
    int topK = 50,
  }) {
    final results = <SearchResult>[];
    final useHybrid = parsedQuery.hasStructuredCues || ftsNormalizedScores.isNotEmpty;

    for (final photo in candidates) {
      final emb = photo.embedding;
      if (emb == null) continue;

      final rawCos = VectorMath.dotNormalized(queryEmbedding, emb);
      final semScore = rawCos < 0.0 ? 0.0 : rawCos;

      if (!useHybrid) {
        results.add(
          SearchResult(
            photo: photo,
            hybridScore: semScore,
            semanticScore: semScore,
            ftsScore: 0.0,
            exifScore: 0.0,
          ),
        );
        continue;
      }

      final ftsScore = (ftsNormalizedScores[photo.assetId] ?? 0.0).clamp(0.0, 1.0);
      final exifScore = _computeExifScore(photo, parsedQuery);
      final total =
          semanticWeight * semScore + ftsWeight * ftsScore + exifWeight * exifScore;

      results.add(
        SearchResult(
          photo: photo,
          hybridScore: total,
          semanticScore: semScore,
          ftsScore: ftsScore,
          exifScore: exifScore,
        ),
      );
    }

    results.sort((a, b) => b.hybridScore.compareTo(a.hybridScore));
    if (results.length > topK) {
      return results.sublist(0, topK);
    }
    return results;
  }

  double _computeExifScore(IndexedPhoto photo, ParsedSearchQuery query) {
    double score = 0.0;
    int signals = 0;

    if (query.startEpochMs != null && query.endEpochMs != null) {
      signals++;
      if (photo.takenAtMs >= query.startEpochMs! &&
          photo.takenAtMs <= query.endEpochMs!) {
        score += 1.0;
      }
    }
    if (query.albumHint != null) {
      signals++;
      if (photo.albumName.toLowerCase().contains(query.albumHint!.toLowerCase())) {
        score += 1.0;
      }
    }
    return signals == 0 ? 0.0 : score / signals;
  }
}
