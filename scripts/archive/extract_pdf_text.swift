import Foundation
import PDFKit
let args = CommandLine.arguments
let pdf = PDFDocument(url: URL(fileURLWithPath: args[1]))!
var pages: [[String: Any]] = []
for i in 0..<pdf.pageCount {
 pages.append(["pdf_page": i+1, "text": pdf.page(at:i)?.string ?? ""])
}
let data = try JSONSerialization.data(withJSONObject: pages, options: [.prettyPrinted, .sortedKeys])
try data.write(to: URL(fileURLWithPath: args[2]))
