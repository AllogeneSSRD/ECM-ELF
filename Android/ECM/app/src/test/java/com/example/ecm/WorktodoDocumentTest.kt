package com.example.ecm

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class WorktodoDocumentTest {
    @Test fun advancingKeepsCommentsAndOtherWorkers() {
        val other = "ECM2=1,2,607,-1,16,0,1,27"
        val first = "ECM2=1,2,521,-1,16,0,1,26"
        val next = "ECM2=1,2,127,-1,16,0,1,28"
        val doc = WorktodoDocument("# note\r\n$first\r\n[Worker #2]\r\n$other\r\n[Worker #1]\r\n$next\r\n")
        assertEquals(listOf(first, next), doc.tasks.map { it.command })
        assertEquals(
            "# note\r\n[Worker #2]\r\n$other\r\n[Worker #1]\r\n$next\r\n",
            doc.advance(doc.tasks.first(), rejected = false),
        )
    }

    @Test fun rejectingOneLineKeepsTheFollowingTask() {
        val doc = WorktodoDocument("ECM2=broken\nECM2=retry\n")
        val updated = doc.advance(doc.tasks.first(), rejected = true)
        assertEquals("# ERROR ECM2=broken\nECM2=retry\n", updated)
        assertEquals("ECM2=retry", WorktodoDocument(updated).tasks.single().command)
    }

    @Test fun advancingRefusesToConsumeAnEditedHead() {
        val assignment = WorktodoDocument("ECM2=original\n").tasks.single()
        val updated = WorktodoDocument("ECM2=edited\n")
        assertThrows(IllegalStateException::class.java) {
            updated.advance(assignment, rejected = false)
        }
    }
}
