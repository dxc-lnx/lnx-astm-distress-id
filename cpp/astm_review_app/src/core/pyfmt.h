// Helpers that reproduce Python's number formatting, csv module and json module output, so the
// files this app writes match the ones review_app/ (Python) writes byte for byte where practical.
#pragma once

#include <QJsonValue>
#include <QString>
#include <QStringList>

#include <optional>
#include <vector>

namespace dr {

// Python round(x, ndigits): correctly rounded, ties to even (on the exact binary value).
double py_round(double x, int ndigits);

// Python str(float) / repr(float): shortest round-trip, '12.0' for integral values.
QString py_float_str(double x);

// Python f'{x:.Nf}': fixed notation, correctly rounded, locale independent.
QString fixed(double x, int decimals);

// review_app/exports.py _fmt(): integral floats print as ints ('12'), others like str(float).
QString fmt_quantity(double x);

// Python natural_key() ordering (session.py): digit runs compare as numbers, text case-insensitively.
bool natural_less(const QString& a, const QString& b);

// ---- csv (Python csv module defaults: ',' delimiter, '"' quote, QUOTE_MINIMAL, '\r\n') ----
QString csv_row(const QStringList& fields);
// Parses CSV text (quoted fields, embedded newlines, "" escapes). Any line ending.
std::vector<QStringList> csv_parse(const QString& text);

// ---- json (Python json.dumps: ensure_ascii, ', ' / ': ' separators, indent) ----
// QJsonObject keys come out sorted rather than in insertion order; Python and this app read
// either.
QString json_string(const QString& s);
QString json_dump(const QJsonValue& v, int indent, int level = 0);

// Parses JSON text keeping object key order, and re-dumps the value of one top-level key the way
// Python's json.load + json.dump(indent=...) would (ints kept, floats as repr). Empty if the text is
// not a JSON object or has no such key.
std::optional<QString> json_redump_member(const QByteArray& text, const QString& key, int indent, int level);

}  // namespace dr
