#!/usr/bin/env python

# SPDX-FileCopyrightText: 2025 Weibo, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# -*- coding: utf-8 -*-

import asyncio
import json
import os
import shlex
import subprocess
from typing import Any, Dict, Optional

from shared.logger import setup_logger
from shared.models.task import ExecutionResult
from shared.status import TaskStatus
from shared.telemetry.decorators import trace_async
from shared.utils.sensitive_data_masker import mask_sensitive_data

from executor.agents.base import Agent
from executor.agents.agno.thinking_step_manager import ThinkingStepManager
from executor.config import config


logger = setup_logger("opencode_agent")


def _extract_opencode_agent_attributes(self, *args, **kwargs) -> Dict[str, Any]:
    """Extract trace attributes from OpencodeAgent instance."""
    return {
        "task.id": str(self.task_id),
        "task.subtask_id": str(self.subtask_id),
        "agent.type": "Opencode",
        "agent.session_id": str(self.session_id),
    }


class OpencodeAgent(Agent):
    """
    Opencode Agent that integrates with Opencode CLI
    """

    def get_name(self) -> str:
        return "Opencode"

    def __init__(self, task_data: Dict[str, Any]):
        """
        Initialize the Opencode Agent

        Args:
            task_data: The task data dictionary
        """
        super().__init__(task_data)
        self.session_id = str(self.task_id)
        self.prompt = task_data.get("prompt", "")
        self.project_path = None

        # Initialize thinking step manager
        self.thinking_manager = ThinkingStepManager(
            progress_reporter=self.report_progress
        )

        # Environment variables for execution
        self.env_vars = os.environ.copy()

    def initialize(self) -> TaskStatus:
        """
        Initialize the Opencode Agent with configuration from task_data.

        Returns:
            TaskStatus: Initialization status
        """
        try:
            logger.info("Initializing Opencode Agent")

            # Map API keys from task data to environment variables
            self._setup_env_vars()

            self.thinking_manager.add_thinking_step_by_key(
                title_key="thinking.initialize_agent", report_immediately=False
            )
            return TaskStatus.SUCCESS
        except Exception as e:
            logger.error(f"Failed to initialize Opencode Agent: {str(e)}")
            self.thinking_manager.add_thinking_step_by_key(
                title_key="thinking.initialize_failed",
                report_immediately=False,
                details={"error": str(e)},
            )
            return TaskStatus.FAILED

    def _setup_env_vars(self):
        """Setup environment variables for Opencode CLI based on task configuration."""
        agent_config = self.task_data.get("bot", [{}])[0].get("agent_config", {})
        env_config = agent_config.get("env", {})

        # Map known provider keys
        # Opencode supports various providers, we need to map our standard keys to what opencode expects
        # Based on docs, it supports standard env vars like OPENAI_API_KEY, ANTHROPIC_API_KEY

        # Copy specific keys from env_config if they exist
        for key, value in env_config.items():
            if value:
                self.env_vars[key] = str(value)

        # Also check task_data['user'] for git credentials if needed, though Opencode might handle git differently
        # For now, let's ensure standard LLM keys are passed if they are in the task env config

        logger.info(f"Environment variables prepared for Opencode execution")

    def pre_execute(self) -> TaskStatus:
        """
        Pre-execution setup for Opencode Agent

        Returns:
            TaskStatus: Pre-execution status
        """
        try:
            git_url = self.task_data.get("git_url")
            # Download code if git_url is provided
            if git_url and git_url != "":
                self.thinking_manager.add_thinking_step_by_key(
                    title_key="thinking.download_code",
                    report_immediately=False,
                    details={"git_url": git_url},
                )
                self.download_code()

            return TaskStatus.SUCCESS
        except Exception as e:
            logger.error(f"Pre-execution failed: {str(e)}")
            self.thinking_manager.add_thinking_step_by_key(
                title_key="thinking.pre_execution_failed",
                report_immediately=False,
                details={"error": str(e)},
            )
            return TaskStatus.FAILED

    def execute(self) -> TaskStatus:
        """
        Execute the Opencode Agent task

        Returns:
            TaskStatus: Execution status
        """
        try:
            # Check if currently running in coroutine
            try:
                loop = asyncio.get_running_loop()
                logger.info("Detected running in an async context, calling execute_async")
                asyncio.create_task(self.execute_async())
                return TaskStatus.RUNNING
            except RuntimeError:
                logger.info("No running event loop detected, using new event loop")
                self.thinking_manager.add_thinking_step_by_key(
                    title_key="thinking.sync_execution", report_immediately=False
                )

                # Setup loop for sync execution
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    return loop.run_until_complete(self._async_execute())
                finally:
                    loop.close()
        except Exception as e:
            return self._handle_execution_error(e, "Opencode Agent execution")

    @trace_async(
        span_name="opencode_execute_async",
        tracer_name="executor.agents.opencode",
        extract_attributes=_extract_opencode_agent_attributes,
    )
    async def execute_async(self) -> TaskStatus:
        """
        Execute Opencode Agent task asynchronously

        Returns:
            TaskStatus: Execution status
        """
        try:
            self.thinking_manager.add_thinking_step_by_key(
                title_key="thinking.async_execution_started", report_immediately=False
            )
            self.report_progress(
                60,
                TaskStatus.RUNNING.value,
                "${{thinking.starting_agent_async}}",
                result=ExecutionResult(
                    thinking=self.thinking_manager.get_thinking_steps()
                ).dict(),
            )

            return await self._async_execute()
        except Exception as e:
            return self._handle_execution_error(e, "Opencode Agent async execution")

    async def _async_execute(self) -> TaskStatus:
        """
        Asynchronous execution of the Opencode Agent task

        Returns:
            TaskStatus: Execution status
        """
        try:
            # Prepare command
            cmd = ["opencode", "run", "--format", "json"]

            # Add model if specified
            agent_config = self.task_data.get("bot", [{}])[0].get("agent_config", {})
            env_config = agent_config.get("env", {})
            model_id = env_config.get("model_id")
            if model_id:
                cmd.extend(["--model", model_id])

            # Add session ID to continue context if needed, or unique session per task
            cmd.extend(["--session", self.session_id])

            # Add prompt
            cmd.append(self.prompt)

            # Determine working directory
            cwd = self.project_path or config.WORKSPACE_ROOT
            if self.project_path:
                logger.info(f"Using project path: {self.project_path}")
            else:
                cwd = os.path.join(config.WORKSPACE_ROOT, str(self.task_id))
                os.makedirs(cwd, exist_ok=True)
                logger.info(f"Using workspace path: {cwd}")

            logger.info(f"Executing command: {shlex.join(cmd)}")

            # Start process
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=self.env_vars
            )

            result_content = ""

            # Process stdout stream
            async for line in process.stdout:
                line_str = line.decode().strip()
                if not line_str:
                    continue

                try:
                    event = json.loads(line_str)
                    await self._handle_event(event)

                    # Accumulate content if it's a content event
                    if event.get("type") == "content" or event.get("type") == "message":
                        content = event.get("content", "")
                        if content:
                            result_content += content

                except json.JSONDecodeError:
                    # Fallback for non-JSON output (e.g. from stderr or unexpected stdout)
                    logger.debug(f"Non-JSON output: {line_str}")
                    if line_str:
                        # Accumulate raw content as result
                        result_content += line_str + "\n"
                        # Treat as thinking or log
                        self.thinking_manager.add_thinking_step(
                            title="Log",
                            details={"message": line_str},
                            report_immediately=False
                        )

            # Wait for process to finish
            return_code = await process.wait()

            if return_code != 0:
                stderr = await process.stderr.read()
                error_msg = stderr.decode().strip()
                logger.error(f"Opencode execution failed with code {return_code}: {error_msg}")
                raise Exception(f"Opencode CLI execution failed: {error_msg}")

            # Report completion
            self.report_progress(
                100,
                TaskStatus.COMPLETED.value,
                "${{thinking.execution_completed}}",
                result=ExecutionResult(
                    value=result_content,
                    thinking=self.thinking_manager.get_thinking_steps()
                ).dict(),
            )

            return TaskStatus.COMPLETED

        except Exception as e:
            return self._handle_execution_error(e, "Opencode async execution")

    async def _handle_event(self, event: Dict[str, Any]):
        """
        Handle structured events from Opencode CLI

        Note: This is based on assumption of event structure.
        Since exact JSON event format wasn't provided in context,
        we implement a generic handler that can be refined.
        """
        event_type = event.get("type")
        logger.debug(f"Received event: {mask_sensitive_data(event)}")

        if event_type == "tool_start" or event_type == "tool_call":
            # Handle tool use
            tool_name = event.get("tool", {}).get("name", "unknown")
            tool_args = event.get("tool", {}).get("args", {})

            tool_details = {
                "type": "assistant",
                "message": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{
                        "type": "tool_use",
                        "name": tool_name,
                        "input": tool_args
                    }]
                }
            }

            self.thinking_manager.add_thinking_step_by_key(
                title_key="thinking.tool_use",
                report_immediately=True,
                details=tool_details
            )

        elif event_type == "tool_end" or event_type == "tool_result":
            # Handle tool result
            tool_result = event.get("result", "")

            tool_result_details = {
                "type": "assistant",
                "message": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{
                        "type": "tool_result",
                        "content": tool_result,
                        "is_error": event.get("is_error", False)
                    }]
                }
            }

            self.thinking_manager.add_thinking_step_by_key(
                title_key="thinking.tool_result",
                report_immediately=True,
                details=tool_result_details
            )

        elif event_type == "content" or event_type == "chunk":
            # Handle content streaming
            content = event.get("content", "")
            if content:
                # We update progress but might not create a new thinking step for every chunk
                # unless we want very granular streaming updates in UI
                self.report_progress(
                    80,
                    TaskStatus.RUNNING.value,
                    "${{thinking.generating_content}}",
                    result=ExecutionResult(
                        thinking=self.thinking_manager.get_thinking_steps()
                    ).dict(),
                )

    def _handle_execution_error(
        self, error: Exception, execution_type: str = "execution"
    ) -> TaskStatus:
        """
        Handle execution error and report progress

        Args:
            error: The exception to handle
            execution_type: Type of execution for logging

        Returns:
            TaskStatus: Failed status
        """
        error_message = str(error)
        logger.exception(f"Error in {execution_type}: {error_message}")

        self.thinking_manager.add_thinking_step_by_key(
            title_key="thinking.execution_failed",
            report_immediately=False,
            details={"error_message": error_message, "execution_type": execution_type},
        )

        self.report_progress(
            100,
            TaskStatus.FAILED.value,
            f"${{thinking.execution_failed}} {execution_type}: {error_message}",
            result=ExecutionResult(
                thinking=self.thinking_manager.get_thinking_steps()
            ).dict(),
        )

        return TaskStatus.FAILED
