import 'dart:typed_data';

import '../../core/utils/turkish_text_utils.dart';

class TokenizedInput {
  const TokenizedInput({
    required this.inputIds,
    required this.attentionMask,
  });

  final Int64List inputIds;
  final Int64List attentionMask;
}

/// Saf Dart WordPiece Tokenizer (ytu-ce-cosmos/turkish-small-bert-uncased vocab.txt uyumlu)
/// + sifir ek model maliyetli, frekans-farkindalikli sozluk-tabanli Turkce Deasciifier.
class TurkishWordPieceTokenizer {
  TurkishWordPieceTokenizer(Map<String, int> vocab)
      : _vocab = vocab,
        _unkId = vocab['[UNK]'] ?? 1,
        _clsId = vocab['[CLS]'] ?? 2,
        _sepId = vocab['[SEP]'] ?? 3,
        _padId = vocab['[PAD]'] ?? 0,
        _asciiToTurkish = _buildAsciiToTurkishMap(vocab);

  factory TurkishWordPieceTokenizer.fromVocabText(String vocabContent) {
    final map = <String, int>{};
    final lines = vocabContent.split(RegExp(r'\r?\n'));
    for (int i = 0; i < lines.length; i++) {
      final token = lines[i].trim();
      if (token.isNotEmpty) {
        map[token] = i;
      }
    }
    return TurkishWordPieceTokenizer(map);
  }

  final Map<String, int> _vocab;
  final Map<String, String> _asciiToTurkish;
  final int _unkId;
  final int _clsId;
  final int _sepId;
  final int _padId;

  static const int _rareAsciiIdThreshold = 12000;
  static const int _coreTurkishIdThreshold = 6000;

  static Map<String, String> _buildAsciiToTurkishMap(Map<String, int> vocab) {
    final entries = vocab.entries.toList()
      ..sort((a, b) => a.value.compareTo(b.value));
    final map = <String, String>{};
    for (final entry in entries) {
      final tok = entry.key;
      if (tok.length < 2 || tok.startsWith('##') || tok.startsWith('[')) {
        continue;
      }
      if (!TurkishTextUtils.containsTurkishSpecialChar(tok)) continue;
      final folded = TurkishTextUtils.foldTurkishToAscii(tok);
      map.putIfAbsent(folded, () => tok);
    }
    return map;
  }

  /// Tek bir kucuk harfli kelimeyi vocab.txt frekansina gore guvenle Turkcelestirir.
  /// Duzgun Turkce kelimelere dokunmaz (sifir gerileme).
  String deasciifyWord(String word) {
    final existingId = _vocab[word];
    final hasTr = TurkishTextUtils.containsTurkishSpecialChar(word);
    if (existingId != null && hasTr) {
      return word;
    }

    final folded = TurkishTextUtils.foldTurkishToAscii(word);
    final trCand = _asciiToTurkish[folded];
    final trCandId = trCand != null ? _vocab[trCand] : null;

    if (existingId != null) {
      if (trCand != null &&
          trCandId != null &&
          existingId > _rareAsciiIdThreshold &&
          trCandId < _coreTurkishIdThreshold) {
        return trCand;
      }
      return word;
    }

    final foldedId = _vocab[folded];
    if (foldedId != null) {
      if (trCand != null &&
          trCandId != null &&
          foldedId > _rareAsciiIdThreshold &&
          trCandId < _coreTurkishIdThreshold) {
        return trCand;
      }
      return folded;
    }

    return trCand ?? word;
  }

  /// Metindeki Turkce karaktersiz (ASCII) yazimlari sozluk-tabanli olarak duzeltir.
  String deasciifyText(String text) {
    final normalized = TurkishTextUtils.normalizeWhitespace(
      TurkishTextUtils.toLowerCaseTr(text),
    );
    if (normalized.isEmpty) return '';
    final tokens = _basicTokenize(normalized);
    return tokens.map(deasciifyWord).join(' ');
  }

  TokenizedInput encode(
    String text, {
    int maxLength = 64,
    bool enableDeasciifier = true,
  }) {
    final normalized = TurkishTextUtils.normalizeWhitespace(
      TurkishTextUtils.toLowerCaseTr(text),
    );
    final basicTokens = _basicTokenize(normalized);
    final pieceIds = <int>[_clsId];

    for (final rawWord in basicTokens) {
      final word = enableDeasciifier ? deasciifyWord(rawWord) : rawWord;
      for (final id in _wordPieceTokenize(word)) {
        if (pieceIds.length >= maxLength - 1) break;
        pieceIds.add(id);
      }
      if (pieceIds.length >= maxLength - 1) break;
    }
    pieceIds.add(_sepId);

    final inputIds = Int64List(maxLength);
    final attentionMask = Int64List(maxLength);
    for (int i = 0; i < maxLength; i++) {
      if (i < pieceIds.length) {
        inputIds[i] = pieceIds[i];
        attentionMask[i] = 1;
      } else {
        inputIds[i] = _padId;
        attentionMask[i] = 0;
      }
    }
    return TokenizedInput(inputIds: inputIds, attentionMask: attentionMask);
  }

  List<String> _basicTokenize(String text) {
    if (text.isEmpty) return const [];
    final spaced = text.replaceAllMapped(
      RegExp(r'([^\w\sçğıöşüÇĞİÖŞÜ])'),
      (m) => ' ${m.group(0)} ',
    );
    return spaced
        .split(RegExp(r'\s+'))
        .where((token) => token.isNotEmpty)
        .toList();
  }

  List<int> _wordPieceTokenize(String word) {
    if (word.length > 100) return [_unkId];
    final ids = <int>[];
    int start = 0;

    while (start < word.length) {
      int end = word.length;
      int? matchedId;

      while (start < end) {
        final sub = start == 0
            ? word.substring(start, end)
            : '##${word.substring(start, end)}';
        final id = _vocab[sub];
        if (id != null) {
          matchedId = id;
          break;
        }
        end--;
      }

      if (matchedId == null) {
        return [_unkId];
      }
      ids.add(matchedId);
      start = end;
    }
    return ids;
  }
}
