/* Decoder of the frame files of the center/boundary website.
 *
 * A frame file packs the points of one sample frame. build_center_boundary_site.py
 * writes its bytes (encode_frame) and has the Python mirror of this decoder
 * (decode_frame): the two must read every bit alike, or the page would show the
 * errors of another view and nothing would look broken. The bytes are little-endian:
 *
 *   offset 0          'CBF1'
 *   offset 4          uint32 n, the number of points
 *   offset 8          uint32 V, the number of prediction views
 *   offset 12         uint32 0, reserved
 *   offset 16         int16 x[n], then int16 y[n], then int16 z[n]: centimetres
 *   offset 16 + 6n    uint8 cls[n]: 0 ignored, 1 ID center, 2 ID boundary,
 *                     3 OOD center, 4 OOD boundary
 *   offset 16 + 7n    uint8 bits[n * ceil(V / 4)]
 *
 * The points are sorted by z, ascending. The bits are point-major, two for each
 * view: view v of point i is in byte i * ceil(V / 4) + (v >> 2), at bits
 * 2 * (v & 3) and 2 * (v & 3) + 1, as TN 0, TP 1, FP 2 or FN 3. An ignored point
 * reads 0 in every view; its class says that it is ignored.
 *
 * On the site the file, frames/NN.txt, holds these bytes as base64 text: the
 * artifact host that serves the site refuses a binary file, and serves .txt.
 * The text is the standard base64 of RFC 4648 (A-Z a-z 0-9 + /), padded with = to
 * a multiple of 4 characters, on one line, as Python's base64.b64encode writes
 * it. The page reads a frame as decodeFrame(bytesFromBase64(text)).
 *
 * bytesFromBase64(text) returns a new ArrayBuffer that holds exactly the decoded
 * bytes. White space around the text is ignored. It throws a CBDecode error for a
 * text that is not such base64, and does not decode it leniently: a lenient
 * decoder (Buffer.from(text, 'base64') reads the URL-safe alphabet and skips what it
 * does not know) would turn a damaged file into wrong points or none. It decodes
 * with atob where there is one (every browser), else with Buffer (node).
 *
 * decodeFrame(arrayBuffer) returns {n, nViews, x, y, z, cls, outcome(v, i)}:
 * x, y and z are Int16Array views and cls is a Uint8Array view of the buffer
 * (nothing is copied), and outcome(v, i) is the 2-bit code of view v at point i.
 * It throws for a buffer that is not a frame file, and outcome throws for a view
 * or a point that does not exist, rather than read the bits of another one.
 *
 * Plain ES5, no dependencies. It is exported as module.exports under node (the
 * test) and as window.CBDecode in a browser.
 */
(function () {
  'use strict';

  var MAGIC = 'CBF1';
  var HEADER_BYTES = 16;

  // The x, y and z arrays are Int16Array views, which read in the byte order of the
  // platform, while the file is little-endian. Every browser and node platform in
  // use is little-endian; this is checked once, here, and decodeFrame refuses to
  // run on any other, rather than return wrong coordinates.
  var LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

  function decodeFrame(buffer) {
    if (!LITTLE_ENDIAN) {
      throw new Error('CBDecode: this platform is big-endian, ' +
                      'but the frame files are little-endian');
    }
    if (Object.prototype.toString.call(buffer) !== '[object ArrayBuffer]') {
      throw new TypeError('CBDecode: decodeFrame wants an ArrayBuffer');
    }
    if (buffer.byteLength < HEADER_BYTES) {
      throw new Error('CBDecode: a frame file has at least ' + HEADER_BYTES +
                      ' bytes, got ' + buffer.byteLength);
    }
    var head = new DataView(buffer, 0, HEADER_BYTES);
    var magic = String.fromCharCode(head.getUint8(0), head.getUint8(1),
                                    head.getUint8(2), head.getUint8(3));
    if (magic !== MAGIC) {
      throw new Error('CBDecode: not a frame file, it starts with ' +
                      JSON.stringify(magic) + ', not ' + JSON.stringify(MAGIC));
    }
    var n = head.getUint32(4, true);
    var nViews = head.getUint32(8, true);
    if (head.getUint32(12, true) !== 0) {
      throw new Error('CBDecode: the reserved word of the header is not 0');
    }
    var perPoint = Math.ceil(nViews / 4);
    var size = HEADER_BYTES + 7 * n + perPoint * n;
    if (buffer.byteLength !== size) {
      throw new Error('CBDecode: ' + n + ' points and ' + nViews + ' views take ' +
                      size + ' bytes, got ' + buffer.byteLength);
    }

    // The offsets of the Int16Array views are even: 16, 16 + 2n and 16 + 4n.
    var x = new Int16Array(buffer, HEADER_BYTES, n);
    var y = new Int16Array(buffer, HEADER_BYTES + 2 * n, n);
    var z = new Int16Array(buffer, HEADER_BYTES + 4 * n, n);
    var cls = new Uint8Array(buffer, HEADER_BYTES + 6 * n, n);
    var bits = new Uint8Array(buffer, HEADER_BYTES + 7 * n, perPoint * n);

    function isIndex(value, count) {
      // an integer from 0 to count - 1; false for undefined, NaN and fractions
      return value === (value | 0) && value >= 0 && value < count;
    }

    function outcome(v, i) {
      if (!isIndex(v, nViews) || !isIndex(i, n)) {
        throw new RangeError('CBDecode: outcome(' + v + ', ' + i + ') is outside the ' +
                             nViews + ' views of ' + n + ' points');
      }
      return (bits[i * perPoint + (v >> 2)] >> ((v & 3) * 2)) & 3;
    }

    return {n: n, nViews: nViews, x: x, y: y, z: z, cls: cls, outcome: outcome};
  }

  // A character that is not one of the 64 of base64. The padding = is not one of them: the = that end the text are
  // counted and cut off before this is tried, so an = anywhere else is found.
  var NOT_BASE64 = /[^A-Za-z0-9+\/]/;

  // ASCII white space, as HTML has it: tab, line feed, form feed, carriage return and space.
  function isSpace(code) {
    return code === 9 || code === 10 || code === 12 || code === 13 || code === 32;
  }

  function notBase64(text, why) {
    return new Error('CBDecode: not base64 text, ' + why + '; the text starts with ' +
                     JSON.stringify(text.slice(0, 24)));
  }

  function bytesFromBase64(text) {
    if (typeof text !== 'string') {
      throw new TypeError('CBDecode: bytesFromBase64 wants a string, got ' + typeof text);
    }
    // The text must be what Python's base64.b64encode writes, apart from white space around it. atob and Buffer
    // each accept more than that (Buffer reads the URL-safe alphabet and skips every other character, atob takes a
    // text without its padding), so the text is checked here first, and both give the same bytes or none.
    var start = 0, end = text.length;
    while (start < end && isSpace(text.charCodeAt(start))) start++;
    while (end > start && isSpace(text.charCodeAt(end - 1))) end--;
    var body = text.substring(start, end);
    var pad = 0;
    while (pad < 3 && body.charAt(body.length - 1 - pad) === '=') pad++;
    if (pad > 2) throw notBase64(text, 'it ends in more than two =');
    // the alphabet first: for an error page or a binary, the first character that is not base64 says it best
    var wrong = body.substring(0, body.length - pad).search(NOT_BASE64);
    if (wrong >= 0) {
      throw notBase64(text, JSON.stringify(body.charAt(wrong)) + ' at character ' + (start + wrong) +
                            ' is not in the alphabet');
    }
    if (body.length % 4 !== 0) {
      throw notBase64(text, body.length + ' characters are not a whole number of groups of 4');
    }

    var bytes, i;
    if (typeof atob === 'function') {                       // a browser
      var binary = atob(body), length = binary.length;
      bytes = new Uint8Array(length);
      for (i = 0; i < length; i++) bytes[i] = binary.charCodeAt(i);
    } else if (typeof Buffer === 'function' && typeof Buffer.from === 'function') {    // node
      var buffer = Buffer.from(body, 'base64');
      // copied: a small Buffer is a slice of a pool shared by others, and its .buffer would be the whole pool
      bytes = new Uint8Array(buffer.length);
      bytes.set(buffer);
    } else {
      throw new Error('CBDecode: this platform has neither atob nor Buffer, so base64 cannot be decoded');
    }
    return bytes.buffer;
  }

  var api = {decodeFrame: decodeFrame, bytesFromBase64: bytesFromBase64};
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  } else {
    window.CBDecode = api;
  }
}());
