import csv
import json
import logging
import os
from datetime import datetime
from html import escape as html_escape

import numpy as np

from toxicity_taxonomy import NON_TOXIC_LABEL

try:
    from openpyxl import Workbook
except ImportError:
    Workbook = None

try:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfbase.ttfonts import TTFError
    from reportlab.platypus import (
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle
    )
except ImportError:
    colors = None


def spreadsheet_safe_value(value):
    """Prevent chat text from being interpreted as a spreadsheet formula."""
    text = '' if value is None else str(value)
    if text.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + text
    return text


class ReportExporter:
    def __init__(self, analyser, confidence_threshold):
        self.analyser = analyser
        self.confidence_threshold = confidence_threshold

    def _classification_for(self, index):
        classifications = getattr(self.analyser, 'classifications', [])
        if index < len(classifications):
            return classifications[index]

        prediction = self.analyser.preds[index]
        probabilities = self.analyser.probas[index]
        labels = self.analyser.model.labels
        try:
            confidence = float(probabilities[labels.index(prediction)])
        except ValueError:
            confidence = float(np.max(probabilities))
        category_matches = (
            []
            if prediction == NON_TOXIC_LABEL
            else [{
                'label': prediction,
                'probability': confidence,
                'threshold': None,
                'source': 'model',
                'threshold_status': 'legacy_single_label'
            }]
        )
        return {
            'prediction': prediction,
            'confidence': confidence,
            'is_toxic': prediction != NON_TOXIC_LABEL,
            'category_matches': category_matches
        }

    def _effective_prediction(self, classification):
        return (
            classification['prediction']
            if classification['confidence'] >= self.confidence_threshold
            else NON_TOXIC_LABEL
        )

    def export(self, path):
        exporters = {
            '.json': self.export_json,
            '.csv': self.export_csv,
            '.xlsx': self.export_excel,
            '.html': self.export_html,
            '.pdf': self.export_pdf
        }
        extension = os.path.splitext(path)[1].lower()
        exporter = exporters.get(extension)
        if exporter is None:
            raise ValueError(f"Неподдерживаемый формат: {extension or 'без расширения'}")
        exporter(path)

    def export_json(self, path):
        data = {
            "export_time": datetime.now().isoformat(),
            "threshold": self.confidence_threshold,
            "messages": []
        }
        for i, message in enumerate(self.analyser.messages):
            item = {
                "sender": message.get('sender', ''),
                "text": message.get('text', ''),
                "timestamp": message.get('timestamp', '')
            }
            if i < len(self.analyser.preds) and i < len(self.analyser.probas):
                classification = self._classification_for(i)
                item["predicted"] = classification['prediction']
                item["effective"] = self._effective_prediction(classification)
                item["confidence"] = classification['confidence']
                item["is_toxic"] = classification['is_toxic']
                item["category_matches"] = classification['category_matches']
                item["probs"] = {
                    self.analyser.model.labels[j]: float(probability)
                    for j, probability in enumerate(self.analyser.probas[i])
                }
            if i < len(self.analyser.sentiments):
                item["sentiment"] = self.analyser.sentiments[i]['sentiment']
                item["sentiment_confidence"] = (
                    self.analyser.sentiments[i]['confidence']
                )
            data["messages"].append(item)

        with open(path, 'w', encoding='utf-8') as output_file:
            json.dump(data, output_file, ensure_ascii=False, indent=2)

    def _spreadsheet_rows(self):
        labels = self.analyser.model.labels
        for index, message in enumerate(self.analyser.messages):
            row = [
                spreadsheet_safe_value(message.get('sender')),
                spreadsheet_safe_value(message.get('text')),
                spreadsheet_safe_value(message.get('timestamp'))
            ]
            if index < len(self.analyser.preds) and index < len(self.analyser.probas):
                classification = self._classification_for(index)
                probabilities = self.analyser.probas[index]
                confidence = classification['confidence']
                effective = self._effective_prediction(classification)
                matched_categories = '; '.join(
                    match['label']
                    for match in classification['category_matches']
                )
                sentiment = (
                    self.analyser.sentiments[index]['sentiment']
                    if index < len(self.analyser.sentiments) else ''
                )
                sentiment_confidence = (
                    self.analyser.sentiments[index]['confidence']
                    if index < len(self.analyser.sentiments) else 0
                )
                row.extend([
                    classification['prediction'],
                    effective,
                    classification['is_toxic'],
                    spreadsheet_safe_value(matched_categories),
                    confidence,
                    sentiment,
                    sentiment_confidence
                ])
                row.extend(float(probability) for probability in probabilities)
            else:
                row.extend(["", "", "", "", "", "", ""])
                row.extend([0] * len(labels))
            yield row

    def export_csv(self, path):
        headers = [
            "Sender", "Text", "Timestamp", "Predicted", "Effective",
            "IsToxic", "MatchedCategories", "Confidence", "Sentiment",
            "SentimentConfidence"
        ] + self.analyser.model.labels
        with open(path, 'w', newline='', encoding='utf-8') as output_file:
            writer = csv.writer(output_file)
            writer.writerow(headers)
            writer.writerows(self._spreadsheet_rows())

    def export_excel(self, path):
        if Workbook is None:
            raise RuntimeError(
                "Для экспорта в Excel установите openpyxl: pip install openpyxl"
            )
        workbook = Workbook()
        worksheet = workbook.active
        worksheet.title = "Анализ токсичности"
        worksheet.append([
            "Sender", "Text", "Timestamp", "Predicted", "Effective",
            "IsToxic", "MatchedCategories", "Confidence", "Sentiment",
            "SentimentConfidence"
        ] + self.analyser.model.labels)
        for row in self._spreadsheet_rows():
            worksheet.append(row)
        workbook.save(path)

    def export_html(self, path):
        html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Отчет анализа токсичности</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        h1 {{ color: #333; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; vertical-align: top; }}
        th {{ background-color: #f2f2f2; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        .toxic {{ background-color: #ffcccc; }}
        .positive {{ color: green; }}
        .negative {{ color: red; }}
        .neutral {{ color: gray; }}
    </style>
</head>
<body>
    <h1>Отчет анализа токсичности чата</h1>
    <p>Дата экспорта: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    <p>Порог уверенности: {self.confidence_threshold}</p>
    <p>Всего сообщений: {len(self.analyser.messages)}</p>
    <table>
        <tr>
            <th>#</th>
            <th>Отправитель</th>
            <th>Текст</th>
            <th>Время</th>
            <th>Предсказанный класс</th>
            <th>Эффективный класс</th>
            <th>Дополнительные категории</th>
            <th>Уверенность</th>
            <th>Тональность</th>
        </tr>
"""
        for index, message in enumerate(self.analyser.messages):
            if index < len(self.analyser.preds) and index < len(self.analyser.probas):
                classification = self._classification_for(index)
                confidence = classification['confidence']
                effective = self._effective_prediction(classification)
                matched_categories = ', '.join(
                    match['label']
                    for match in classification['category_matches']
                )
                sentiment = (
                    self.analyser.sentiments[index]['sentiment']
                    if index < len(self.analyser.sentiments) else ''
                )
                sentiment_class = {
                    'позитивный': 'positive',
                    'негативный': 'negative'
                }.get(sentiment, 'neutral')
                row_class = "toxic" if classification['is_toxic'] else ""
                html += f"""
        <tr class="{row_class}">
            <td>{index + 1}</td>
            <td>{html_escape(str(message.get('sender') or ''))}</td>
            <td>{html_escape(str(message.get('text') or ''))}</td>
            <td>{html_escape(str(message.get('timestamp') or ''))}</td>
            <td>{html_escape(str(classification['prediction']))}</td>
            <td>{html_escape(str(effective))}</td>
            <td>{html_escape(matched_categories)}</td>
            <td>{confidence:.3f}</td>
            <td class="{sentiment_class}">{html_escape(str(sentiment))}</td>
        </tr>"""
            else:
                html += f"""
        <tr>
            <td>{index + 1}</td>
            <td>{html_escape(str(message.get('sender') or ''))}</td>
            <td>{html_escape(str(message.get('text') or ''))}</td>
            <td>{html_escape(str(message.get('timestamp') or ''))}</td>
            <td colspan="5">Нет данных</td>
        </tr>"""
        html += """
    </table>
</body>
</html>"""
        with open(path, 'w', encoding='utf-8') as output_file:
            output_file.write(html)

    def export_pdf(self, path):
        if colors is None:
            raise RuntimeError(
                "Для экспорта в PDF установите reportlab: pip install reportlab"
            )

        font_name = 'Helvetica'
        possible_paths = [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/DejaVuSans.ttf"
        ]
        for font_path in possible_paths:
            if os.path.exists(font_path):
                try:
                    if 'ReportFont' not in pdfmetrics.getRegisteredFontNames():
                        pdfmetrics.registerFont(TTFont('ReportFont', font_path))
                    font_name = 'ReportFont'
                    break
                except (OSError, ValueError, TTFError) as error:
                    logging.warning("Не удалось зарегистрировать шрифт %s: %s", font_path, error)

        document = SimpleDocTemplate(
            path,
            pagesize=A4,
            rightMargin=10 * mm,
            leftMargin=10 * mm,
            topMargin=15 * mm,
            bottomMargin=15 * mm
        )
        elements = []
        styles = getSampleStyleSheet()
        styles.add(ParagraphStyle(
            name='Russian',
            fontName=font_name,
            fontSize=8,
            leading=10
        ))
        styles.add(ParagraphStyle(
            name='RussianBold',
            fontName=font_name,
            fontSize=12,
            leading=14,
            alignment=TA_CENTER,
            textColor=colors.HexColor('#2c3e50')
        ))
        elements.append(Paragraph(
            "<b>Отчет анализа токсичности чата</b>",
            styles['RussianBold']
        ))
        elements.append(Spacer(1, 5 * mm))
        elements.append(Paragraph(
            f"Дата экспорта: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br/>"
            f"Порог уверенности: {self.confidence_threshold}<br/>"
            f"Всего сообщений: {len(self.analyser.messages)}",
            styles['Russian']
        ))
        elements.append(Spacer(1, 5 * mm))

        data = [[
            "#", "Отправитель", "Текст", "Класс", "Эфф. класс",
            "Доп. категории", "Уверенность", "Тональность"
        ]]
        for index, message in enumerate(self.analyser.messages):
            if index < len(self.analyser.preds) and index < len(self.analyser.probas):
                classification = self._classification_for(index)
                confidence = classification['confidence']
                effective = self._effective_prediction(classification)
                matched_categories = ', '.join(
                    match['label']
                    for match in classification['category_matches']
                )
                sentiment = (
                    self.analyser.sentiments[index]['sentiment']
                    if index < len(self.analyser.sentiments) else ''
                )
                text = str(message.get('text') or '')
                text = text[:200] + "..." if len(text) > 200 else text
                row = [
                    str(index + 1),
                    Paragraph(html_escape(str(message.get('sender') or '')), styles['Russian']),
                    Paragraph(html_escape(text), styles['Russian']),
                    classification['prediction'],
                    effective,
                    Paragraph(html_escape(matched_categories), styles['Russian']),
                    f"{confidence:.3f}",
                    sentiment
                ]
            else:
                row = [
                    str(index + 1),
                    Paragraph(html_escape(str(message.get('sender') or '')), styles['Russian']),
                    Paragraph(html_escape(str(message.get('text') or '')), styles['Russian']),
                    "Нет данных", "", "", "", ""
                ]
            data.append(row)

        table = Table(data, repeatRows=1)
        style = TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f2f2f2')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('FONTNAME', (0, 0), (-1, -1), font_name),
            ('FONTSIZE', (0, 0), (-1, 0), 9),
            ('FONTSIZE', (0, 1), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 5),
            ('TOPPADDING', (0, 0), (-1, 0), 5),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('BOX', (0, 0), (-1, -1), 0.5, colors.black)
        ])
        for row_index in range(1, len(data)):
            if data[row_index][3] and data[row_index][3] != NON_TOXIC_LABEL:
                style.add(
                    'BACKGROUND',
                    (0, row_index),
                    (-1, row_index),
                    colors.HexColor('#ffcccc')
                )
        table.setStyle(style)
        elements.append(table)
        document.build(elements)
