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
}
