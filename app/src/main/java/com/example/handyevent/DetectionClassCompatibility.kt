package com.example.handyevent

/** Model-local IDs are not a shared class vocabulary. Compatibility is only an association
 * candidate gate; equal categories do not establish the same physical object.
 */
internal object DetectionClassCompatibility {
    enum class Model { DAGR_DSEC, EVENT_PERSON_YOLO, MOS_PEDRO }
    enum class Category { ROAD_VEHICLE, PERSON }

    fun category(model: Model, classId: Int): Category? = when (model) {
        // Pinned DAGr DSEC source: classes=(car,pedestrian); bus/truck also map to car.
        Model.DAGR_DSEC -> when (classId) { 0 -> Category.ROAD_VEHICLE; 1 -> Category.PERSON; else -> null }
        // Bundled YOLO metadata names={0:person}; MOS source emits person as class 0.
        Model.EVENT_PERSON_YOLO, Model.MOS_PEDRO -> if (classId == 0) Category.PERSON else null
    }

    fun compatible(firstModel: Model, firstId: Int, secondModel: Model, secondId: Int): Boolean {
        val first = category(firstModel, firstId) ?: return false
        return first == category(secondModel, secondId)
    }
}
