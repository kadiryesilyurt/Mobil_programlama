import '../../core/utils/turkish_text_utils.dart';
import '../../domain/entities/indexed_photo.dart';

/// Turkce dogal dil isteminden yapisal EXIF/album ipuclarini (yil, mevsim, album) ayirir.
class TurkishQueryParser {
  const TurkishQueryParser();

  static final RegExp _yearPattern = RegExp(r'\b(20\d{2})\b');

  ParsedSearchQuery parse(String rawPrompt, {DateTime? now}) {
    final reference = now ?? DateTime.now();
    final lower = TurkishTextUtils.normalizeWhitespace(
      TurkishTextUtils.toLowerCaseTr(rawPrompt),
    );

    int? startMs;
    int? endMs;
    String? albumHint;
    final ftsTerms = <String>[];
    String semantic = lower;

    // 1) Yil tespiti (orn. "2025")
    final yearMatch = _yearPattern.firstMatch(lower);
    if (yearMatch != null) {
      final year = int.parse(yearMatch.group(1)!);
      startMs = DateTime(year, 1, 1).millisecondsSinceEpoch;
      endMs = DateTime(year, 12, 31, 23, 59, 59).millisecondsSinceEpoch;
      ftsTerms.add(year.toString());
      semantic = semantic.replaceAll(yearMatch.group(0)!, '');
    } else if (lower.contains('geçen yaz')) {
      final year = reference.month >= 9 ? reference.year : reference.year - 1;
      startMs = DateTime(year, 6, 1).millisecondsSinceEpoch;
      endMs = DateTime(year, 8, 31, 23, 59, 59).millisecondsSinceEpoch;
      semantic = semantic.replaceAll('geçen yaz', '');
    } else if (lower.contains('geçen kış')) {
      final year = reference.year - 1;
      startMs = DateTime(year, 12, 1).millisecondsSinceEpoch;
      endMs = DateTime(year + 1, 2, 28, 23, 59, 59).millisecondsSinceEpoch;
      semantic = semantic.replaceAll('geçen kış', '');
    }

    // 2) Sik kullanilan album ipuclari
    if (lower.contains('ekran görüntüsü') || lower.contains('screenshot')) {
      albumHint = 'Screenshots';
      ftsTerms.add('screenshots');
    } else if (lower.contains('whatsapp')) {
      albumHint = 'WhatsApp';
      ftsTerms.add('whatsapp');
    }

    final cleanSemantic = TurkishTextUtils.normalizeWhitespace(semantic);
    return ParsedSearchQuery(
      rawPrompt: rawPrompt,
      semanticPrompt: cleanSemantic.isEmpty ? lower : cleanSemantic,
      startEpochMs: startMs,
      endEpochMs: endMs,
      albumHint: albumHint,
      ftsTerms: ftsTerms,
    );
  }
}
