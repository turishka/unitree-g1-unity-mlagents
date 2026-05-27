using System.Collections.Generic;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

public class G1BalanceAgent : Agent
{
    [Header("Robot")]
    public Transform robotRoot;
    public ArticulationBody rootBody;
    public List<ArticulationBody> joints = new List<ArticulationBody>();

    [Header("Command")]
    public float targetForwardSpeed = 0.0f;
    public float targetLateralSpeed = 0.0f;
    public float targetYawRate = 0.0f;

    [Header("Control")]
    public float maxJointTargetOffsetDegrees = 3f;
    public float actionSmoothing = 0.03f;

    [Header("Fall Detection")]
    public float minHeight = 0.30f;
    public float minUprightDot = 0.15f;

    private Vector3 startRootPosition;
    private Quaternion startRootRotation;

    private readonly List<ArticulationBody> allBodies = new List<ArticulationBody>();
    private readonly List<float> allInitialJointPositions = new List<float>();
    private readonly List<float> initialTargets = new List<float>();
    private readonly List<float> smoothedActions = new List<float>();

    public override void Initialize()
    {
        if (robotRoot == null)
        {
            robotRoot = transform;
        }

        if (rootBody == null)
        {
            rootBody = GetComponentInChildren<ArticulationBody>();
        }

        if (rootBody == null)
        {
            Debug.LogError("G1BalanceAgent: Root Body is not assigned.");
            return;
        }

        startRootPosition = rootBody.transform.position;
        startRootRotation = rootBody.transform.rotation;

        CacheInitialRobotState();
    }

    private void CacheInitialRobotState()
    {
        allBodies.Clear();
        allInitialJointPositions.Clear();

        foreach (ArticulationBody body in GetComponentsInChildren<ArticulationBody>())
        {
            allBodies.Add(body);

            if (body.jointPosition.dofCount > 0)
            {
                allInitialJointPositions.Add(body.jointPosition[0]);
            }
            else
            {
                allInitialJointPositions.Add(0f);
            }
        }

        initialTargets.Clear();
        smoothedActions.Clear();

        for (int i = 0; i < joints.Count; i++)
        {
            if (joints[i] != null)
            {
                initialTargets.Add(joints[i].xDrive.target);
            }
            else
            {
                initialTargets.Add(0f);
            }

            smoothedActions.Add(0f);
        }
    }

    public override void OnEpisodeBegin()
    {
        ResetRobot();
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        if (rootBody == null)
        {
            int fallbackObservationCount = 14 + joints.Count * 2;

            for (int i = 0; i < fallbackObservationCount; i++)
            {
                sensor.AddObservation(0f);
            }

            return;
        }

        Vector3 localVelocity = rootBody.transform.InverseTransformDirection(rootBody.linearVelocity);
        Vector3 localAngularVelocity = rootBody.transform.InverseTransformDirection(rootBody.angularVelocity);
        Vector3 localUp = rootBody.transform.InverseTransformDirection(Vector3.up);

        sensor.AddObservation(localVelocity / 5f);                         // 3
        sensor.AddObservation(localAngularVelocity / 10f);                 // 3
        sensor.AddObservation(localUp);                                    // 3
        sensor.AddObservation(rootBody.transform.position.y);              // 1
        sensor.AddObservation(Vector3.Dot(rootBody.transform.up, Vector3.up)); // 1

        sensor.AddObservation(targetForwardSpeed / 2f);                    // 1
        sensor.AddObservation(targetLateralSpeed / 2f);                    // 1
        sensor.AddObservation(targetYawRate / 3f);                         // 1

        for (int i = 0; i < joints.Count; i++)
        {
            ArticulationBody joint = joints[i];

            float position = 0f;
            float velocity = 0f;

            if (joint != null && joint.jointPosition.dofCount > 0)
            {
                position = joint.jointPosition[0];
            }

            if (joint != null && joint.jointVelocity.dofCount > 0)
            {
                velocity = joint.jointVelocity[0];
            }

            sensor.AddObservation(position / Mathf.PI);
            sensor.AddObservation(velocity / 20f);
        }
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        if (rootBody == null || joints.Count == 0)
        {
            AddReward(-0.001f);
            return;
        }

        ApplyActions(actions);

        float height = rootBody.transform.position.y;
        float uprightDot = Vector3.Dot(rootBody.transform.up, Vector3.up);
        float upright = Mathf.Clamp01(uprightDot);

        Vector3 localVelocity = rootBody.transform.InverseTransformDirection(rootBody.linearVelocity);
        Vector3 localAngularVelocity = rootBody.transform.InverseTransformDirection(rootBody.angularVelocity);

        float actionMagnitude = GetActionMagnitude(actions);

        bool fallen =
            height < minHeight ||
            uprightDot < minUprightDot;

        if (!fallen)
        {
            float stillness =
                Mathf.Exp(-0.7f * localAngularVelocity.magnitude) *
                Mathf.Exp(-0.3f * localVelocity.magnitude);

            float balanceScore = upright * stillness;

            AddReward(0.02f);                    // reward за живой шаг
            AddReward(0.08f * balanceScore);     // reward за вертикальность и стабильность
            AddReward(0.01f * Mathf.Clamp01(height));
            AddReward(-0.0002f * actionMagnitude);
        }

        if (fallen)
        {
            AddReward(-3.0f);
            EndEpisode();
        }
    }

    private void ApplyActions(ActionBuffers actions)
    {
        ActionSegment<float> continuous = actions.ContinuousActions;

        int count = Mathf.Min(joints.Count, continuous.Length);

        for (int i = 0; i < count; i++)
        {
            ArticulationBody joint = joints[i];

            if (joint == null)
            {
                continue;
            }

            float rawAction = Mathf.Clamp(continuous[i], -1f, 1f);
            smoothedActions[i] = Mathf.Lerp(smoothedActions[i], rawAction, actionSmoothing);

            ArticulationDrive drive = joint.xDrive;
            drive.target = initialTargets[i] + smoothedActions[i] * maxJointTargetOffsetDegrees;
            joint.xDrive = drive;
        }
    }

    private float GetActionMagnitude(ActionBuffers actions)
    {
        ActionSegment<float> continuous = actions.ContinuousActions;

        float sum = 0f;

        for (int i = 0; i < continuous.Length; i++)
        {
            sum += Mathf.Abs(continuous[i]);
        }

        return sum;
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        ActionSegment<float> continuous = actionsOut.ContinuousActions;

        for (int i = 0; i < continuous.Length; i++)
        {
            continuous[i] = 0f;
        }
    }

    private void ResetRobot()
    {
        if (rootBody == null)
        {
            return;
        }

        rootBody.TeleportRoot(startRootPosition, startRootRotation);

        for (int i = 0; i < allBodies.Count; i++)
        {
            ArticulationBody body = allBodies[i];

            body.linearVelocity = Vector3.zero;
            body.angularVelocity = Vector3.zero;

            if (body.jointPosition.dofCount > 0)
            {
                body.jointPosition = new ArticulationReducedSpace(allInitialJointPositions[i]);
            }

            if (body.jointVelocity.dofCount > 0)
            {
                body.jointVelocity = new ArticulationReducedSpace(0f);
            }
        }

        for (int i = 0; i < smoothedActions.Count; i++)
        {
            smoothedActions[i] = 0f;
        }

        for (int i = 0; i < joints.Count; i++)
        {
            if (joints[i] == null)
            {
                continue;
            }

            ArticulationDrive drive = joints[i].xDrive;

            if (i < initialTargets.Count)
            {
                drive.target = initialTargets[i];
            }

            joints[i].xDrive = drive;
        }
    }
}