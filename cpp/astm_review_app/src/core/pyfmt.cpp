#include "core/pyfmt.h"

#include <QByteArray>
#include <QJsonArray>
#include <QJsonObject>

#include <charconv>
#include <cmath>
#include <string>

namespace dr {

namespace {

std::string to_chars_fixed(double x, int decimals) {
  char buf[512];
  auto res = std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::fixed, decimals);
  return std::string(buf, res.ptr);
}

std::string to_chars_shortest(double x, std::chars_format fmt) {
  char buf[512];
  auto res = std::to_chars(buf, buf + sizeof(buf), x, fmt);
  return std::string(buf, res.ptr);
}

// One piece of a natural sort key: a digit run (compared numerically) or text.
struct KeyPart {
  bool number = false;
  QString text;  // lower-cased text, or the digit run without leading zeros
};

std::vector<KeyPart> natural_key(const QString& s) {
  // Same shape as re.split(r'(\d+)', s): text, number, text, ..., always starting with text
  std::vector<KeyPart> parts;
  KeyPart cur;
  for (QChar c : s) {
    bool digit = c.isDigit();
    if (digit != cur.number) {
      parts.push_back(cur);
      cur = KeyPart{digit, QString()};
    }
    cur.text += digit ? QChar(u'0' + c.digitValue()) : c;
  }
  parts.push_back(cur);
  for (auto& p : parts) {
    if (p.number) {
      int i = 0;
      while (i < p.text.size() - 1 && p.text[i] == u'0') ++i;
      p.text = p.text.mid(i);
    } else {
      p.text = p.text.toLower();
    }
  }
  return parts;
}

int compare_part(const KeyPart& a, const KeyPart& b) {
  if (a.number) {  // parts at the same index always have the same kind
    if (a.text.size() != b.text.size()) return a.text.size() < b.text.size() ? -1 : 1;
  }
  int c = QString::compare(a.text, b.text, Qt::CaseSensitive);
  return c < 0 ? -1 : (c > 0 ? 1 : 0);
}

}  // namespace

double py_round(double x, int ndigits) {
  if (!std::isfinite(x)) return x;
  std::string s = to_chars_fixed(x, ndigits);
#if defined(_LIBCPP_VERSION) && _LIBCPP_VERSION < 200000
  // Apple's libc++ (Xcode 16) has no floating-point from_chars; Qt's parser is also exact and
  // ignores the C locale
  return QByteArray::fromStdString(s).toDouble();
#else
  double out = 0.0;
  std::from_chars(s.data(), s.data() + s.size(), out);
  return out;
#endif
}

QString py_float_str(double x) {
  if (std::isnan(x)) return QStringLiteral("nan");
  if (std::isinf(x)) return x > 0 ? QStringLiteral("inf") : QStringLiteral("-inf");
  std::string sci = to_chars_shortest(x, std::chars_format::scientific);
  int exp = std::stoi(sci.substr(sci.find('e') + 1));
  if (exp < -4 || exp >= 16) return QString::fromStdString(sci);
  std::string s = to_chars_shortest(x, std::chars_format::fixed);
  if (s.find('.') == std::string::npos) s += ".0";
  return QString::fromStdString(s);
}

QString fixed(double x, int decimals) { return QString::fromStdString(to_chars_fixed(x, decimals)); }

QString fmt_quantity(double x) {
  if (std::isfinite(x) && x == std::trunc(x)) {
    return QString::fromStdString(to_chars_fixed(x == 0.0 ? 0.0 : x, 0));  // int(-0.0) prints 0
  }
  return py_float_str(x);
}

bool natural_less(const QString& a, const QString& b) {
  auto ka = natural_key(a), kb = natural_key(b);
  size_t n = std::min(ka.size(), kb.size());
  for (size_t i = 0; i < n; ++i) {
    int c = compare_part(ka[i], kb[i]);
    if (c) return c < 0;
  }
  return ka.size() < kb.size();
}

QString csv_row(const QStringList& fields) {
  if (fields.size() == 1 && fields[0].isEmpty()) return QStringLiteral("\"\"\r\n");
  QStringList out;
  for (const QString& f : fields) {
    if (f.contains(u',') || f.contains(u'"') || f.contains(u'\r') || f.contains(u'\n')) {
      QString q = f;
      q.replace(u'"', QStringLiteral("\"\""));
      out << u'"' + q + u'"';
    } else {
      out << f;
    }
  }
  return out.join(u',') + QStringLiteral("\r\n");
}

std::vector<QStringList> csv_parse(const QString& text) {
  std::vector<QStringList> rows;
  QStringList row;
  QString field;
  bool in_quotes = false, field_started = false;
  const int n = text.size();
  for (int i = 0; i < n; ++i) {
    QChar c = text[i];
    if (in_quotes) {
      if (c == u'"') {
        if (i + 1 < n && text[i + 1] == u'"') {
          field += u'"';
          ++i;
        } else {
          in_quotes = false;
        }
      } else {
        field += c;
      }
      continue;
    }
    if (c == u'"' && !field_started) {
      in_quotes = field_started = true;
    } else if (c == u',') {
      row << field;
      field.clear();
      field_started = false;
    } else if (c == u'\r' || c == u'\n') {
      if (c == u'\r' && i + 1 < n && text[i + 1] == u'\n') ++i;
      row << field;
      if (!(row.size() == 1 && row[0].isEmpty() && !field_started)) rows.push_back(row);
      row.clear();
      field.clear();
      field_started = false;
    } else {
      field += c;
      field_started = true;
    }
  }
  if (field_started || !field.isEmpty() || !row.isEmpty()) {
    row << field;
    rows.push_back(row);
  }
  return rows;
}

QString json_string(const QString& s) {
  QString out = QStringLiteral("\"");
  for (QChar c : s) {
    ushort u = c.unicode();
    switch (u) {
      case '"': out += QStringLiteral("\\\""); break;
      case '\\': out += QStringLiteral("\\\\"); break;
      case '\n': out += QStringLiteral("\\n"); break;
      case '\r': out += QStringLiteral("\\r"); break;
      case '\t': out += QStringLiteral("\\t"); break;
      case '\b': out += QStringLiteral("\\b"); break;
      case '\f': out += QStringLiteral("\\f"); break;
      default:
        if (u < 0x20 || u > 0x7e) {
          out += QStringLiteral("\\u%1").arg(u, 4, 16, QChar(u'0'));
        } else {
          out += c;
        }
    }
  }
  return out + u'"';
}

QString json_dump(const QJsonValue& v, int indent, int level) {
  const QString pad_in = QString(indent * (level + 1), u' ');
  const QString pad_out = QString(indent * level, u' ');
  switch (v.type()) {
    case QJsonValue::Null:
    case QJsonValue::Undefined:
      return QStringLiteral("null");
    case QJsonValue::Bool:
      return v.toBool() ? QStringLiteral("true") : QStringLiteral("false");
    case QJsonValue::Double: {
      double d = v.toDouble();
      if (std::isfinite(d) && d == std::trunc(d) && std::fabs(d) < 1e15) return QString::number(qint64(d));
      if (std::isnan(d)) return QStringLiteral("NaN");
      if (std::isinf(d)) return d > 0 ? QStringLiteral("Infinity") : QStringLiteral("-Infinity");
      return py_float_str(d);
    }
    case QJsonValue::String:
      return json_string(v.toString());
    case QJsonValue::Array: {
      QJsonArray a = v.toArray();
      if (a.isEmpty()) return QStringLiteral("[]");
      QStringList items;
      for (const auto& x : a) items << pad_in + json_dump(x, indent, level + 1);
      return QStringLiteral("[\n") + items.join(QStringLiteral(",\n")) + u'\n' + pad_out + u']';
    }
    case QJsonValue::Object: {
      QJsonObject o = v.toObject();
      if (o.isEmpty()) return QStringLiteral("{}");
      QStringList items;
      for (auto it = o.begin(); it != o.end(); ++it) {
        items << pad_in + json_string(it.key()) + QStringLiteral(": ") + json_dump(it.value(), indent, level + 1);
      }
      return QStringLiteral("{\n") + items.join(QStringLiteral(",\n")) + u'\n' + pad_out + u'}';
    }
  }
  return QStringLiteral("null");
}

namespace {

// Minimal order-preserving JSON reader for json_redump_member.
struct JNode {
  enum Type { Null, Bool, Number, String, Array, Object } type = Null;
  bool b = false;
  QString text;  // string value, or the number token
  std::vector<JNode> items;
  std::vector<std::pair<QString, JNode>> members;
};

class JParser {
 public:
  explicit JParser(const QString& s) : s_(s) {}
  bool parse(JNode* out) {
    if (!value(out)) return false;
    ws();
    return i_ == s_.size();
  }

 private:
  void ws() {
    while (i_ < s_.size() && (s_[i_] == u' ' || s_[i_] == u'\t' || s_[i_] == u'\n' || s_[i_] == u'\r')) ++i_;
  }
  bool lit(const char* word) {
    const QString w = QString::fromLatin1(word);
    if (s_.mid(i_, w.size()) != w) return false;
    i_ += w.size();
    return true;
  }
  bool str(QString* out) {
    if (i_ >= s_.size() || s_[i_] != u'"') return false;
    ++i_;
    while (i_ < s_.size() && s_[i_] != u'"') {
      QChar c = s_[i_++];
      if (c != u'\\') {
        *out += c;
        continue;
      }
      if (i_ >= s_.size()) return false;
      c = s_[i_++];
      switch (c.unicode()) {
        case 'n': *out += u'\n'; break;
        case 't': *out += u'\t'; break;
        case 'r': *out += u'\r'; break;
        case 'b': *out += u'\b'; break;
        case 'f': *out += u'\f'; break;
        case 'u': {
          bool ok = false;
          const ushort u = s_.mid(i_, 4).toUShort(&ok, 16);
          if (!ok) return false;
          *out += QChar(u);
          i_ += 4;
          break;
        }
        default: *out += c;
      }
    }
    if (i_ >= s_.size()) return false;
    ++i_;
    return true;
  }
  bool value(JNode* n) {
    ws();
    if (i_ >= s_.size()) return false;
    const QChar c = s_[i_];
    if (c == u'{') {
      n->type = JNode::Object;
      ++i_;
      ws();
      if (i_ < s_.size() && s_[i_] == u'}') return ++i_, true;
      while (true) {
        ws();
        QString key;
        if (!str(&key)) return false;
        ws();
        if (i_ >= s_.size() || s_[i_] != u':') return false;
        ++i_;
        JNode child;
        if (!value(&child)) return false;
        n->members.emplace_back(key, std::move(child));
        ws();
        if (i_ < s_.size() && s_[i_] == u',') {
          ++i_;
          continue;
        }
        if (i_ < s_.size() && s_[i_] == u'}') return ++i_, true;
        return false;
      }
    }
    if (c == u'[') {
      n->type = JNode::Array;
      ++i_;
      ws();
      if (i_ < s_.size() && s_[i_] == u']') return ++i_, true;
      while (true) {
        JNode child;
        if (!value(&child)) return false;
        n->items.push_back(std::move(child));
        ws();
        if (i_ < s_.size() && s_[i_] == u',') {
          ++i_;
          continue;
        }
        if (i_ < s_.size() && s_[i_] == u']') return ++i_, true;
        return false;
      }
    }
    if (c == u'"') {
      n->type = JNode::String;
      return str(&n->text);
    }
    if (lit("true")) return n->type = JNode::Bool, n->b = true, true;
    if (lit("false")) return n->type = JNode::Bool, n->b = false, true;
    if (lit("null")) return n->type = JNode::Null, true;
    const int start = i_;
    while (i_ < s_.size() && (s_[i_].isDigit() || QStringLiteral("+-.eE").contains(s_[i_]))) ++i_;
    if (i_ == start) return false;
    n->type = JNode::Number;
    n->text = s_.mid(start, i_ - start);
    return true;
  }

  const QString& s_;
  int i_ = 0;
};

QString jdump(const JNode& n, int indent, int level) {
  const QString pad_in = QString(indent * (level + 1), u' ');
  const QString pad_out = QString(indent * level, u' ');
  switch (n.type) {
    case JNode::Null: return QStringLiteral("null");
    case JNode::Bool: return n.b ? QStringLiteral("true") : QStringLiteral("false");
    case JNode::String: return json_string(n.text);
    case JNode::Number: {
      const bool is_int = !n.text.contains(u'.') && !n.text.contains(u'e') && !n.text.contains(u'E');
      return is_int ? n.text : py_float_str(n.text.toDouble());
    }
    case JNode::Array: {
      if (n.items.empty()) return QStringLiteral("[]");
      QStringList parts;
      for (const auto& x : n.items) parts << pad_in + jdump(x, indent, level + 1);
      return QStringLiteral("[\n") + parts.join(QStringLiteral(",\n")) + u'\n' + pad_out + u']';
    }
    case JNode::Object: {
      if (n.members.empty()) return QStringLiteral("{}");
      QStringList parts;
      for (const auto& [k, v] : n.members) parts << pad_in + json_string(k) + QStringLiteral(": ") + jdump(v, indent, level + 1);
      return QStringLiteral("{\n") + parts.join(QStringLiteral(",\n")) + u'\n' + pad_out + u'}';
    }
  }
  return QStringLiteral("null");
}

}  // namespace

std::optional<QString> json_redump_member(const QByteArray& text, const QString& key, int indent, int level) {
  const QString s = QString::fromUtf8(text);
  JNode root;
  if (!JParser(s).parse(&root) || root.type != JNode::Object) return std::nullopt;
  const JNode* found = nullptr;
  for (const auto& [k, v] : root.members) {
    if (k == key) found = &v;  // like a Python dict, a repeated key keeps the last value
  }
  if (!found) return std::nullopt;
  return jdump(*found, indent, level);
}

}  // namespace dr
