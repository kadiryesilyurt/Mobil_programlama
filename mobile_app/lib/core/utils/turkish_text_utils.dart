/// Turkce alfabeye duyarli (İ->i, I->ı) metin normalizasyon yardimcilari.
class TurkishTextUtils {
  const TurkishTextUtils._();

  static String toLowerCaseTr(String input) {
    final buffer = StringBuffer();
    for (int i = 0; i < input.length; i++) {
      final ch = input[i];
      switch (ch) {
        case 'İ':
          buffer.write('i');
          break;
        case 'I':
          buffer.write('ı');
          break;
        case 'Ç':
          buffer.write('ç');
          break;
        case 'Ğ':
          buffer.write('ğ');
          break;
        case 'Ö':
          buffer.write('ö');
          break;
        case 'Ş':
          buffer.write('ş');
          break;
        case 'Ü':
          buffer.write('ü');
          break;
        default:
          buffer.write(ch.toLowerCase());
      }
    }
    return buffer.toString();
  }

  static String normalizeWhitespace(String input) {
    return input.trim().replaceAll(RegExp(r'\s+'), ' ');
  }

  static bool containsTurkishSpecialChar(String input) {
    for (int i = 0; i < input.length; i++) {
      switch (input[i]) {
        case 'ç':
        case 'ğ':
        case 'ı':
        case 'ö':
        case 'ş':
        case 'ü':
          return true;
      }
    }
    return false;
  }

  /// Turkce ozel karakterleri ASCII karsiligina indirger (deasciifier iskeleti icin).
  static String foldTurkishToAscii(String input) {
    final buffer = StringBuffer();
    for (int i = 0; i < input.length; i++) {
      final ch = input[i];
      switch (ch) {
        case 'ç':
          buffer.write('c');
          break;
        case 'ğ':
          buffer.write('g');
          break;
        case 'ı':
          buffer.write('i');
          break;
        case 'ö':
          buffer.write('o');
          break;
        case 'ş':
          buffer.write('s');
          break;
        case 'ü':
          buffer.write('u');
          break;
        default:
          buffer.write(ch);
      }
    }
    return buffer.toString();
  }
}
