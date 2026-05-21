import XCTest
import Foundation
@testable import DTLNAecCoreML

final class MemoryRegressionTests: XCTestCase {

  /// Resident physical footprint in bytes (same metric Activity Monitor / `footprint` report).
  private func physFootprintBytes() -> UInt64 {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
      MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
      $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    return kr == KERN_SUCCESS ? info.phys_footprint : 0
  }

  /// A long recording streamed through the AEC must NOT accumulate CoreML output
  /// buffers. The processor's ring buffers are fixed at 4096 samples, so audio is
  /// fed in small chunks and `processNearEnd` is called many times — exactly how
  /// the host app drives it: one long-lived loop that never returns to a run loop
  /// until the whole recording is processed.
  ///
  /// Each frame runs two `MLModel.prediction(from:)` calls, which return
  /// autoreleased, GPU-backed `MLMultiArray` outputs. Without a per-frame
  /// `autoreleasepool` inside `processNearEnd`, those outputs pile up across every
  /// call until the enclosing pool drains, ballooning footprint into the hundreds
  /// of MB / GBs and eventually crashing CoreML with MLE5BindEmptyMemoryObjectToPort.
  ///
  /// IMPORTANT: do not wrap the streaming loop below in `autoreleasepool` — that
  /// would mask the very pile-up this test exists to catch. The drain must come
  /// from inside `processNearEnd`.
  func testLongRunDoesNotAccumulateAutoreleasedOutputs() throws {
    let processor = DTLNAecEchoProcessor(modelSize: .small)
    try processor.loadModelsFromPackage()

    // 64ms chunks: < the 4096-sample ring capacity and a multiple of the
    // 128-sample block shift, so each call drains the rings to empty and the
    // next chunk never overflows. ~5 min of audio -> ~37.5k frames -> ~75k
    // CoreML predictions, all draining into the caller's autorelease pool.
    let seconds = 300
    let chunk = 1024
    let iterations = (16_000 * seconds) / chunk
    let farChunk = [Float](repeating: 0.1, count: chunk)
    let nearChunk = [Float](repeating: 0.2, count: chunk)

    // Warm up one chunk so lazy CoreML/model-init allocations don't count
    // against the measured delta.
    processor.feedFarEnd(farChunk)
    _ = processor.processNearEnd(nearChunk)

    let before = physFootprintBytes()
    for _ in 0..<iterations {
      processor.feedFarEnd(farChunk)
      _ = processor.processNearEnd(nearChunk)
    }
    let after = physFootprintBytes()

    // Signed delta on purpose: when other tests have already raised the
    // footprint high-water mark, `after` can be <= `before`, which would
    // underflow an unsigned subtraction into a bogus huge value. Negative
    // growth simply means no accumulation, which passes.
    let growthMB = (Double(after) - Double(before)) / 1_048_576
    // Generous threshold: real leak is hundreds of MB -> GBs; fixed path is tens.
    XCTAssertLessThan(
      growthMB, 200,
      "AEC accumulated \(String(format: "%.0f", growthMB)) MB over \(seconds)s of audio — autorelease pile-up regression"
    )
  }
}
